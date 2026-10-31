package curator

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/pedro/go-niceclip-pkg/models"
)

// GenerateCopywritingParallel executa chamadas concorrentes de LLM (worker pool de até 4 goroutines)
// para enriquecer os candidatos virais com títulos magnéticos, descrição e hashtags em PT-BR.
func GenerateCopywritingParallel(cands []CandidateWindow, cfg models.LLMConfig, enabled bool) []models.ClipMetadata {
	results := make([]models.ClipMetadata, len(cands))
	if !enabled {
		for i, c := range cands {
			results[i] = fallbackMetadata(i, c, cfg.DefaultHashtags)
		}
		return results
	}

	var wg sync.WaitGroup
	sem := make(chan struct{}, 4)

	for i, cand := range cands {
		wg.Add(1)
		go func(idx int, c CandidateWindow) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			meta, err := callLLMProvider(c, cfg)
			if err != nil || meta.Title == "" {
				meta = fallbackMetadata(idx, c, cfg.DefaultHashtags)
			}
			results[idx] = meta
		}(i, cand)
	}

	wg.Wait()
	return results
}

func callLLMProvider(cand CandidateWindow, cfg models.LLMConfig) (models.ClipMetadata, error) {
	prov := strings.ToLower(strings.TrimSpace(cfg.Provider))
	if prov == "" {
		prov = "ollama"
	}
	excerpt := cand.RawText
	if len(excerpt) > 450 {
		excerpt = excerpt[:450]
	}
	prompt := fmt.Sprintf(
		`Gere um JSON estrito com {"title":"TÍTULO VIRAL CURTO EM CAPS COM EMOJI","description":"frase engajadora para TikTok/Shorts"} baseado nesta transcrição de live (Score %.0f): "%s"`,
		cand.ViralScore, excerpt,
	)

	client := &http.Client{Timeout: 8 * time.Second}

	switch prov {
	case "ollama":
		baseURL := strings.TrimRight(cfg.OllamaURL, "/")
		if envURL := os.Getenv("OLLAMA_BASE_URL"); envURL != "" {
			baseURL = strings.TrimRight(envURL, "/")
		}
		if baseURL == "" {
			baseURL = "http://localhost:11434"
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
		if err != nil {
			return models.ClipMetadata{}, err
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return models.ClipMetadata{}, fmt.Errorf("status %d", resp.StatusCode)
		}
		var out struct {
			Response string `json:"response"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			return models.ClipMetadata{}, err
		}
		return parseLLMJSON(out.Response, cand, cfg.DefaultHashtags)
	}

	return models.ClipMetadata{}, fmt.Errorf("provedor %s indisponível ou sem chave configurada", prov)
}

func parseLLMJSON(raw string, cand CandidateWindow, defaultTags []string) (models.ClipMetadata, error) {
	var parsed struct {
		Title       string   `json:"title"`
		Description string   `json:"description"`
		Hashtags    []string `json:"hashtags"`
	}
	if err := json.Unmarshal([]byte(raw), &parsed); err != nil {
		return models.ClipMetadata{}, err
	}
	if strings.TrimSpace(parsed.Title) == "" {
		return models.ClipMetadata{}, fmt.Errorf("título vazio")
	}
	tags := parsed.Hashtags
	if len(tags) == 0 {
		tags = defaultTags
	}
	if len(tags) == 0 {
		tags = []string{"#gaming", "#clutch", "#viral", "#shorts"}
	}
	return models.ClipMetadata{
		Title:       strings.TrimSpace(parsed.Title),
		Description: strings.TrimSpace(parsed.Description),
		Hashtags:    tags,
		Category:    cand.Category,
		Reasoning:   cand.Reasoning,
	}, nil
}

func fallbackMetadata(idx int, cand CandidateWindow, defaultTags []string) models.ClipMetadata {
	tags := defaultTags
	if len(tags) == 0 {
		tags = []string{"#gaming", "#clutch", "#streamer", "#twitch", "#shorts"}
	}
	words := strings.Fields(cand.RawText)
	snippet := "MOMENTO INSANO NA LIVE"
	if len(words) > 0 {
		take := 5
		if len(words) < take {
			take = len(words)
		}
		snippet = strings.ToUpper(strings.Join(words[:take], " "))
	}
	badge := "🔥"
	if cand.Tier == "S" {
		badge = "⚡"
	}
	title := fmt.Sprintf("%s %s (CORTE #%d)", snippet, badge, idx+1)
	desc := fmt.Sprintf("Momento Tier %s (Score %.0f) detectado pelo ViralScorer v4.0! %s", cand.Tier, cand.ViralScore, cand.Reasoning)
	return models.ClipMetadata{
		Title:       title,
		Description: desc,
		Hashtags:    tags,
		Category:    cand.Category,
		Reasoning:   cand.Reasoning,
	}
}
