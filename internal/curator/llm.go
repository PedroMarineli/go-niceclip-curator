package curator

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/pedro/go-niceclip-pkg/models"
)

type llmDirectorVerdict struct {
	SemanticScore float64  `json:"semantic_score"`
	Discard       bool     `json:"discard"`
	IdealStartSec *float64 `json:"ideal_start_sec,omitempty"`
	IdealEndSec   *float64 `json:"ideal_end_sec,omitempty"`
	Title         string   `json:"title"`
	Description   string   `json:"description"`
	Hashtags      []string `json:"hashtags"`
	Reasoning     string   `json:"reasoning,omitempty"`
}

// DiscoverSemanticMoments (Story & Humor Hunter) analisa a transcrição com timestamps para
// encontrar momentos de alto valor narrativo, piadas, histórias ou polêmicas que falaram
// em volume normal (sem grito) e por isso poderiam passar batido pelo detector puramente acústico.
// Na v4.1, particiona a live em blocos temporais uniformes para cobrir 100% da transmissão
// (não truncando aos primeiros minutos).
func DiscoverSemanticMoments(
	tp *models.TranscriptPayload,
	cfg models.LLMConfig,
	curatorCfg models.CuratorConfig,
	enabled bool,
) []CandidateWindow {
	if !enabled || tp == nil || isOfflineProvider(cfg.Provider) {
		return nil
	}
	words := FlattenTranscriptWords(tp)
	if len(words) < 60 {
		return nil
	}

	totalDur := tp.Duration
	if totalDur <= 0 && len(words) > 0 {
		totalDur = words[len(words)-1].End + 1.0
	}

	minDur := curatorCfg.MinClipDuration
	maxDur := curatorCfg.MaxClipDuration
	if minDur <= 0 {
		minDur = 20
	}
	if maxDur <= minDur {
		maxDur = 55
	}

	// Particiona a live em até 4 blocos temporais uniformes para varrer 100% da timeline
	const maxChunkDur = 900.0 // 15 minutos por bloco
	numChunks := int(math.Ceil(totalDur / maxChunkDur))
	if numChunks < 1 {
		numChunks = 1
	}
	if numChunks > 4 {
		numChunks = 4 // Limite seguro de chamadas simultâneas
	}
	chunkSpan := totalDur / float64(numChunks)

	type chunkResult struct {
		moments []CandidateWindow
	}
	resultsChan := make(chan chunkResult, numChunks)
	var wg sync.WaitGroup

	for cIdx := 0; cIdx < numChunks; cIdx++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			cStart := float64(idx) * chunkSpan
			cEnd := float64(idx+1) * chunkSpan
			if idx > 0 {
				cStart = math.Max(0, cStart-15.0) // Overlap para não cortar histórias no limite
			}

			// Filtra palavras pertencentes a este intervalo da live
			var blockWords []models.CaptionWord
			for _, w := range words {
				if w.Start >= cStart && w.Start <= cEnd {
					blockWords = append(blockWords, w)
				}
			}
			if len(blockWords) < 25 {
				return
			}

			var sb strings.Builder
			lastBucket := -10.0
			for _, w := range blockWords {
				if w.Start-lastBucket >= 6.0 {
					sb.WriteString(fmt.Sprintf("\n[%.1fs] ", w.Start))
					lastBucket = w.Start
				}
				sb.WriteString(w.Text + " ")
				if sb.Len() > 6500 {
					break
				}
			}

			prompt := fmt.Sprintf(
				`Você é um Diretor de Cortes Virais para TikTok/Shorts/Reels analisando o trecho de %.0fs até %.0fs da live. Leia a transcrição abaixo marcada com segundos [Xs] e identifique até 2 momentos de OURO SEMÂNTICO (histórias engraçadas, piadas, revelações, tretas, conselhos fortes ou momentos épicos) com duração entre %.0fs e %.0fs cada.
Retorne APENAS um JSON válido no formato:
{"moments":[{"start_sec":12.0,"end_sec":42.0,"score":88,"reason":"História engraçada com punchline clara"}]}
Transcrição:
%s`,
				cStart, cEnd, minDur, maxDur, sb.String(),
			)

			rawResp, err := sendPromptToLLM(prompt, cfg, 14*time.Second)
			if err != nil {
				return
			}

			clean := cleanJSONFence(rawResp)
			var parsed struct {
				Moments []struct {
					StartSec float64 `json:"start_sec"`
					EndSec   float64 `json:"end_sec"`
					Score    float64 `json:"score"`
					Reason   string  `json:"reason"`
				} `json:"moments"`
			}
			if err := json.Unmarshal([]byte(clean), &parsed); err != nil {
				return
			}

			var chunkDiscovered []CandidateWindow
			for _, m := range parsed.Moments {
				if m.EndSec <= m.StartSec || m.StartSec < 0 {
					continue
				}
				s := math.Max(0, m.StartSec)
				e := math.Min(totalDur, m.EndSec)
				if e-s < minDur*0.75 {
					e = math.Min(totalDur, s+minDur)
				}
				if e-s > maxDur*1.15 {
					e = s + maxDur
				}
				relWords := SliceRelativeWords(words, s, e)
				rawTxt := JoinWordsText(relWords)
				if len(relWords) < 6 {
					continue
				}
				sc := m.Score
				if sc < 65 {
					sc = 78.0
				}
				if sc > 98 {
					sc = 98.0
				}
				tier := "A"
				if sc >= curatorCfg.TierSThreshold {
					tier = "S"
				}
				reason := strings.TrimSpace(m.Reason)
				if reason == "" {
					reason = "Momento narrativo/humorístico selecionado pela IA Diretora."
				}
				chunkDiscovered = append(chunkDiscovered, CandidateWindow{
					StartSec:   math.Round(s*100) / 100,
					EndSec:     math.Round(e*100) / 100,
					ClimaxSec:  math.Round(((e-s)*0.6)*100) / 100,
					ViralScore: sc,
					Tier:       tier,
					Category:   "ai_story_hunter",
					Reasoning:  reason,
					Words:      relWords,
					RawText:    rawTxt,
					Explanation: models.ViralExplanation{
						AcousticEnergyPercent: 70.0,
						VisualMotionPercent:   50.0,
						SpeechTriggers:        ExtractSpeechTriggers(rawTxt),
						ExplanationSummary:    fmt.Sprintf("Destaque narrativo aos %02d:%02d: %s", int(s)/60, int(s)%60, reason),
					},
				})
			}
			resultsChan <- chunkResult{moments: chunkDiscovered}
		}(cIdx)
	}

	wg.Wait()
	close(resultsChan)

	var discovered []CandidateWindow
	for r := range resultsChan {
		discovered = append(discovered, r.moments...)
	}
	return discovered
}

// DirectAndCurateCandidates atua como o Diretor de Corte em 4 frentes simultâneas para cada pré-candidato:
// 1. Julga o valor semântico real (semantic_score 0..100) e sinaliza falsos positivos (discard: true).
// 2. Faz Smart Trim Semântico (ideal_start_sec / ideal_end_sec) cortando início sem contexto e encerrando após a punchline.
// 3. Gera Título Viral, Descrição, Hashtags e Justificativa na mesma chamada.
// 4. Reordena os candidatos combinando Score Matemático + Score Semântico e retorna os Top maxClips.
func DirectAndCurateCandidates(
	cands []CandidateWindow,
	allWords []models.CaptionWord,
	cfg models.LLMConfig,
	curatorCfg models.CuratorConfig,
	maxClips int,
	enabled bool,
) ([]CandidateWindow, []models.ClipMetadata) {
	if maxClips <= 0 {
		maxClips = 10
	}
	if len(cands) == 0 {
		return nil, nil
	}

	if !enabled || isOfflineProvider(cfg.Provider) {
		if len(cands) > maxClips {
			cands = cands[:maxClips]
		}
		metas := make([]models.ClipMetadata, len(cands))
		for i, c := range cands {
			metas[i] = fallbackMetadata(i, c, cfg.DefaultHashtags)
		}
		return cands, metas
	}

	type directedItem struct {
		cand    CandidateWindow
		meta    models.ClipMetadata
		discard bool
	}

	items := make([]directedItem, len(cands))
	var wg sync.WaitGroup
	sem := make(chan struct{}, 4)

	minDur := curatorCfg.MinClipDuration
	if minDur <= 0 {
		minDur = 18.0
	}
	maxDur := curatorCfg.MaxClipDuration
	if maxDur <= minDur {
		maxDur = minDur + 35.0
	}

	for i, cand := range cands {
		wg.Add(1)
		go func(idx int, c CandidateWindow) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			verdict, err := callLLMDirector(c, allWords, cfg, curatorCfg.ContentMode)
			if err != nil || strings.TrimSpace(verdict.Title) == "" {
				items[idx] = directedItem{
					cand:    c,
					meta:    fallbackMetadata(idx, c, cfg.DefaultHashtags),
					discard: false,
				}
				return
			}

			// 1. Smart Trim Semântico (ajusta início e fim se a LLM indicar corte de gordura válido)
			if verdict.IdealStartSec != nil && verdict.IdealEndSec != nil && len(allWords) > 0 {
				is := *verdict.IdealStartSec
				ie := *verdict.IdealEndSec
				if is >= c.StartSec-2.0 && ie <= c.EndSec+2.0 && (ie-is) >= minDur*0.70 && (ie-is) <= maxDur*1.15 {
					c.StartSec = math.Round(math.Max(0, is)*100) / 100
					c.EndSec = math.Round(ie*100) / 100
					c.Words = SliceRelativeWords(allWords, c.StartSec, c.EndSec)
					c.RawText = JoinWordsText(c.Words)
				}
			}

			// 2. Combina Score Matemático (55%) + Score Semântico da LLM (45%)
			if verdict.SemanticScore > 0 {
				blended := (c.ViralScore * 0.55) + (verdict.SemanticScore * 0.45)
				c.ViralScore = math.Min(99.5, math.Max(10.0, math.Round(blended*10)/10))
				if c.ViralScore >= curatorCfg.TierSThreshold {
					c.Tier = "S"
				} else if c.ViralScore >= curatorCfg.TierAThreshold {
					c.Tier = "A"
				} else {
					c.Tier = "B"
				}
			}

			if strings.TrimSpace(verdict.Reasoning) != "" {
				c.Reasoning = strings.TrimSpace(verdict.Reasoning)
			}

			tags := verdict.Hashtags
			if len(tags) == 0 {
				tags = cfg.DefaultHashtags
			}
			if len(tags) == 0 {
				tags = []string{"#gaming", "#clutch", "#viral", "#shorts"}
			}

			meta := models.ClipMetadata{
				Title:       strings.TrimSpace(verdict.Title),
				Description: strings.TrimSpace(verdict.Description),
				Hashtags:    tags,
				Category:    c.Category,
				Reasoning:   c.Reasoning,
			}

			items[idx] = directedItem{
				cand:    c,
				meta:    meta,
				discard: verdict.Discard || (verdict.SemanticScore > 0 && verdict.SemanticScore < 35),
			}
		}(i, cand)
	}

	wg.Wait()

	// Filtra candidatos descartados pela LLM (garantindo que nunca fique zerado se houver ao menos 1 corte)
	var kept []directedItem
	var discarded []directedItem
	for _, it := range items {
		if it.discard {
			discarded = append(discarded, it)
		} else {
			kept = append(kept, it)
		}
	}
	if len(kept) == 0 {
		kept = discarded
	}

	// Ordena pelo novo ViralScore híbrido (Matemática + IA Semântica)
	sort.Slice(kept, func(i, j int) bool {
		return kept[i].cand.ViralScore > kept[j].cand.ViralScore
	})

	if len(kept) > maxClips {
		kept = kept[:maxClips]
	}

	outCands := make([]CandidateWindow, len(kept))
	outMetas := make([]models.ClipMetadata, len(kept))
	for i, it := range kept {
		outCands[i] = it.cand
		outMetas[i] = it.meta
	}
	return outCands, outMetas
}

// GenerateCopywritingParallel mantém compatibilidade caso chamado isoladamente.
func GenerateCopywritingParallel(cands []CandidateWindow, cfg models.LLMConfig, enabled bool) []models.ClipMetadata {
	_, metas := DirectAndCurateCandidates(cands, nil, cfg, models.DefaultSystemConfig().Curator, len(cands), enabled)
	return metas
}

func isOfflineProvider(prov string) bool {
	p := strings.ToLower(strings.TrimSpace(prov))
	return p == "none" || p == "offline"
}

func callLLMDirector(cand CandidateWindow, allWords []models.CaptionWord, cfg models.LLMConfig, contentMode string) (llmDirectorVerdict, error) {
	// Constrói transcrição com timestamps absolutos a cada ~2.5s para que a LLM possa fazer Smart Trim preciso
	var timedBuilder strings.Builder
	lastT := -5.0
	for _, w := range cand.Words {
		absT := cand.StartSec + w.Start
		if absT-lastT >= 2.5 {
			timedBuilder.WriteString(fmt.Sprintf("[%.1fs] ", absT))
			lastT = absT
		}
		timedBuilder.WriteString(w.Text + " ")
		if timedBuilder.Len() > 900 {
			break
		}
	}
	timedExcerpt := strings.TrimSpace(timedBuilder.String())
	if timedExcerpt == "" {
		timedExcerpt = cand.RawText
	}

	signal := cand.Explanation.ExplanationSummary
	if signal == "" {
		signal = cand.Reasoning
	}
	prompt := fmt.Sprintf(
		`Você é um Diretor Técnico de Edição de Vídeo analisando um trecho (Modo: %s | Janela: %.1fs até %.1fs | Score: %.0f | Sinal: %s).
Transcrição com timestamps:
"%s"

Avalie o trecho e retorne APENAS um JSON válido com estas chaves:
- "semantic_score": nota de 0 a 100 para o interesse e relevância factual do conteúdo.
- "discard": true APENAS se o trecho for ruído sem sentido/conversa morta sem nenhum contexto; caso contrário false.
- "ideal_start_sec": número float entre %.1f e %.1f onde o assunto realmente começa (cortando silêncio inicial).
- "ideal_end_sec": número float entre %.1f e %.1f logo após a conclusão da fala.
- "title": "Título factual e objetivo em português descrevendo o momento (sem clickbait ou emojis sensacionalistas)"
- "description": "Resumo conciso e informativo em português sobre o que ocorre no corte"
- "hashtags": ["#shorts","#conteudo"]
- "reasoning": "1 frase curta explicando objetivamente o destaque"`,
		contentMode, cand.StartSec, cand.EndSec, cand.ViralScore, signal,
		timedExcerpt,
		cand.StartSec, cand.EndSec,
		cand.StartSec, cand.EndSec,
	)

	raw, err := sendPromptToLLM(prompt, cfg, 11*time.Second)
	if err != nil {
		return llmDirectorVerdict{}, err
	}
	return parseDirectorJSON(raw)
}

func sendPromptToLLM(prompt string, cfg models.LLMConfig, timeout time.Duration) (string, error) {
	prov := strings.ToLower(strings.TrimSpace(cfg.Provider))
	if prov == "" {
		prov = "ollama"
	}
	client := &http.Client{Timeout: timeout}

	switch prov {
	case "ollama":
		baseURL := strings.TrimRight(cfg.OllamaURL, "/")
		if envURL := os.Getenv("OLLAMA_BASE_URL"); envURL != "" && (baseURL == "" || strings.Contains(baseURL, "localhost")) {
			baseURL = strings.TrimRight(envURL, "/")
		}
		if baseURL == "" {
			baseURL = "http://host.docker.internal:11434"
		}
		model := cfg.OllamaModel
		if model == "" {
			model = "qwen2.5:7b"
		}
		body, _ := json.Marshal(map[string]interface{}{
			"model":  model,
			"prompt": prompt,
			"stream": false,
			"format": "json",
		})
		resp, err := client.Post(baseURL+"/api/generate", "application/json", bytes.NewReader(body))
		if err != nil && strings.Contains(baseURL, "localhost") {
			altURL := strings.Replace(baseURL, "localhost", "host.docker.internal", 1)
			resp, err = client.Post(altURL+"/api/generate", "application/json", bytes.NewReader(body))
		}
		if err != nil {
			return "", err
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return "", fmt.Errorf("status %d", resp.StatusCode)
		}
		var out struct {
			Response string `json:"response"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			return "", err
		}
		return out.Response, nil

	case "gemini":
		apiKey := ""
		if cfg.GeminiAPIKey != nil {
			apiKey = strings.TrimSpace(*cfg.GeminiAPIKey)
		}
		if apiKey == "" {
			apiKey = strings.TrimSpace(os.Getenv("GEMINI_API_KEY"))
		}
		if apiKey == "" {
			return "", fmt.Errorf("gemini_api_key não configurada")
		}
		model := strings.TrimSpace(cfg.GeminiModel)
		if model == "" {
			model = "gemini-3.5-flash"
		}

		sendGemini := func(m string) (string, int, error) {
			endpoint := fmt.Sprintf("https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s", m, apiKey)
			body, _ := json.Marshal(map[string]interface{}{
				"contents": []map[string]interface{}{
					{
						"parts": []map[string]string{
							{"text": prompt},
						},
					},
				},
				"generationConfig": map[string]interface{}{
					"responseMimeType": "application/json",
					"temperature":      cfg.Temperature,
				},
			})
			resp, err := client.Post(endpoint, "application/json", bytes.NewReader(body))
			if err != nil {
				return "", 0, err
			}
			defer resp.Body.Close()
			rawBytes, _ := io.ReadAll(resp.Body)
			if resp.StatusCode != http.StatusOK {
				return string(rawBytes), resp.StatusCode, fmt.Errorf("gemini status %d: %s", resp.StatusCode, string(rawBytes))
			}
			var gemResp struct {
				Candidates []struct {
					Content struct {
						Parts []struct {
							Text string `json:"text"`
						} `json:"parts"`
					} `json:"content"`
				} `json:"candidates"`
			}
			if err := json.Unmarshal(rawBytes, &gemResp); err != nil || len(gemResp.Candidates) == 0 || len(gemResp.Candidates[0].Content.Parts) == 0 {
				return "", resp.StatusCode, fmt.Errorf("resposta gemini inválida")
			}
			return gemResp.Candidates[0].Content.Parts[0].Text, http.StatusOK, nil
		}

		text, code, err := sendGemini(model)
		if err != nil && (code == http.StatusNotFound || strings.Contains(err.Error(), "404")) {
			if model != "gemini-3.5-flash-lite" {
				text, code, err = sendGemini("gemini-3.5-flash-lite")
			}
			if err != nil && (code == http.StatusNotFound || strings.Contains(err.Error(), "404")) && model != "gemini-1.5-flash" {
				text, _, err = sendGemini("gemini-1.5-flash")
			}
		}
		if err != nil {
			return "", err
		}
		return text, nil

	case "groq", "openai":
		apiKey := ""
		endpoint := "https://api.openai.com/v1/chat/completions"
		model := "gpt-4o-mini"
		if cfg.OpenAIModel != "" {
			model = cfg.OpenAIModel
		}
		if prov == "groq" {
			endpoint = "https://api.groq.com/openai/v1/chat/completions"
			model = "llama-3.3-70b-versatile"
			if cfg.GroqModel != "" {
				model = cfg.GroqModel
			}
			if cfg.GroqAPIKey != nil {
				apiKey = strings.TrimSpace(*cfg.GroqAPIKey)
			}
			if apiKey == "" {
				apiKey = strings.TrimSpace(os.Getenv("GROQ_API_KEY"))
			}
		} else {
			if cfg.OpenAIAPIKey != nil {
				apiKey = strings.TrimSpace(*cfg.OpenAIAPIKey)
			}
			if apiKey == "" {
				apiKey = strings.TrimSpace(os.Getenv("OPENAI_API_KEY"))
			}
		}
		if apiKey == "" {
			return "", fmt.Errorf("%s api key não configurada", prov)
		}
		body, _ := json.Marshal(map[string]interface{}{
			"model": model,
			"messages": []map[string]string{
				{"role": "system", "content": "Você é um Diretor de Cortes Virais. Responda estritamente em JSON válido."},
				{"role": "user", "content": prompt},
			},
			"response_format": map[string]string{"type": "json_object"},
			"temperature":     cfg.Temperature,
		})
		req, err := http.NewRequest(http.MethodPost, endpoint, bytes.NewReader(body))
		if err != nil {
			return "", err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+apiKey)
		resp, err := client.Do(req)
		if err != nil {
			return "", err
		}
		defer resp.Body.Close()
		rawBytes, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != http.StatusOK {
			return "", fmt.Errorf("%s status %d: %s", prov, resp.StatusCode, string(rawBytes))
		}
		var chatResp struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(rawBytes, &chatResp); err != nil || len(chatResp.Choices) == 0 {
			return "", fmt.Errorf("resposta %s inválida", prov)
		}
		return chatResp.Choices[0].Message.Content, nil
	}

	return "", fmt.Errorf("provedor %s indisponível", prov)
}

func cleanJSONFence(raw string) string {
	clean := strings.TrimSpace(raw)
	clean = strings.TrimPrefix(clean, "```json")
	clean = strings.TrimPrefix(clean, "```")
	clean = strings.TrimSuffix(clean, "```")
	return strings.TrimSpace(clean)
}

func parseDirectorJSON(raw string) (llmDirectorVerdict, error) {
	clean := cleanJSONFence(raw)
	var v llmDirectorVerdict
	if err := json.Unmarshal([]byte(clean), &v); err != nil {
		return llmDirectorVerdict{}, err
	}
	if strings.TrimSpace(v.Title) == "" {
		return llmDirectorVerdict{}, fmt.Errorf("título vazio")
	}
	return v, nil
}

func fallbackMetadata(idx int, cand CandidateWindow, defaultTags []string) models.ClipMetadata {
	tags := defaultTags
	if len(tags) == 0 {
		tags = []string{"#shorts", "#gaming", "#viral"}
	}
	startMin := int(cand.StartSec) / 60
	startSec := int(cand.StartSec) % 60
	endMin := int(cand.EndSec) / 60
	endSec := int(cand.EndSec) % 60
	title := fmt.Sprintf("Destaque %02d • [%02d:%02d - %02d:%02d]", idx+1, startMin, startSec, endMin, endSec)
	desc := cand.Explanation.ExplanationSummary
	if strings.TrimSpace(desc) == "" {
		desc = fmt.Sprintf("Destaque aos %02d:%02d com Score Viral de %.0f (Nível %s).", startMin, startSec, cand.ViralScore, cand.Tier)
	} else {
		desc = fmt.Sprintf("%s (Score Viral: %.0f, Nível %s)", desc, cand.ViralScore, cand.Tier)
	}
	return models.ClipMetadata{
		Title:       title,
		Description: desc,
		Hashtags:    tags,
		Category:    cand.Category,
		Reasoning:   cand.Reasoning,
	}
}
