// Package curator implementa o motor ViralScorer v4.1 (Janelamento Dinâmico Multi-Escala,
// Pesos Adaptativos por Estilo de Conteúdo, Trim de Silêncio nas Bordas, Natural Boundary Snapping
// e Direção de Corte assistida por LLM).
package curator

import (
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/pedro/go-niceclip-pkg/models"
)

var (
	actionKeywordsRegex  = regexp.MustCompile(`(?i)\b(clutch|ace|penta|quadra|triple|capa|headshot|isolado|ganhamos|gg|amassei|joguei muito|1v5|1v4|1v3|clipa|clipa isso|matou|matei|bala|nice|boa)\b`)
	emotionKeywordsRegex = regexp.MustCompile(`(?i)\b(mentira|imposs[ií]vel|caraca|meu deus|n[aã]o acredito|insano|absurdo|morri|corre|socorro|pelo amor de deus|que isso|nossa senhora|bizarro|surreal)\b`)
	humorKeywordsRegex   = regexp.MustCompile(`(?i)\b(kkkk+|haha+|chorei|engra[cç]ado|piada|rindo|intank[aá]vel|tankei|perdi tudo|quebrei|vergonha|mico|zoeira|trollou)\b`)
	storyKeywordsRegex   = regexp.MustCompile(`(?i)\b(segredo|verdade|nunca contei|hist[oó]ria|pol[eê]mica|treta|cancelado|confesso|aconteceu|explicar|opini[aã]o|sincero|fofoca|revelar)\b`)
	hookKeywordsRegex    = regexp.MustCompile(`(?i)\b(olha isso|presta aten[cç][aã]o|como assim|voc[eê] viu|espera|mano do c[eé]u|gente|escuta s[oó]|sabe o que|vou falar a real|para tudo)\b`)
)

type CandidateWindow struct {
	StartSec    float64
	EndSec      float64
	ClimaxSec   float64
	ViralScore  float64
	Tier        string
	Category    string
	Reasoning   string
	Words       []models.CaptionWord
	RawText     string
	Explanation models.ViralExplanation
}

type modeWeights struct {
	peakRMS  float64
	avgRMS   float64
	motion   float64
	speech   float64
	action   float64
	emotion  float64
	humor    float64
	story    float64
	hook     float64
	leadIn   float64
}

func resolveModeWeights(contentMode string) modeWeights {
	switch strings.ToLower(strings.TrimSpace(contentMode)) {
	case "just_chatting", "react", "irl":
		return modeWeights{
			peakRMS: 16.0, avgRMS: 10.0, motion: 10.0, speech: 16.0,
			action: 3.5, emotion: 6.0, humor: 7.0, story: 6.5, hook: 7.5,
			leadIn: 0.60,
		}
	case "podcast", "debate", "story":
		return modeWeights{
			peakRMS: 10.0, avgRMS: 9.0, motion: 5.0, speech: 22.0,
			action: 2.0, emotion: 5.0, humor: 5.5, story: 8.5, hook: 8.5,
			leadIn: 0.55,
		}
	case "fast_shorts", "highlights":
		return modeWeights{
			peakRMS: 30.0, avgRMS: 14.0, motion: 14.0, speech: 11.0,
			action: 6.5, emotion: 6.5, humor: 5.0, story: 3.0, hook: 6.0,
			leadIn: 0.68,
		}
	default: // "gaming_action"
		return modeWeights{
			peakRMS: 25.0, avgRMS: 12.0, motion: 13.0, speech: 12.0,
			action: 6.0, emotion: 5.5, humor: 4.5, story: 4.0, hook: 6.5,
			leadIn: 0.65,
		}
	}
}

// ScoreAndExtractCandidates executa o algoritmo multimodal ViralScorer v4.1 com janelamento
// dinâmico multi-escala (curto, médio e longo), pesos adaptativos por estilo de live e
// remoção automática de silêncio nas pontas.
func ScoreAndExtractCandidates(
	tp *models.TranscriptPayload,
	energy *models.AudioEnergyMap,
	motion *models.VisualMotionMap,
	cfg models.CuratorConfig,
	req *models.JobProcessRequest,
) []CandidateWindow {
	minDur := cfg.MinClipDuration
	maxDur := cfg.MaxClipDuration
	maxClips := cfg.MaxClips
	stepSec := cfg.StepS
	contentMode := cfg.ContentMode
	if stepSec <= 0 {
		stepSec = 3.0
	}
	if req != nil {
		if req.MinClipDuration != nil && *req.MinClipDuration >= 5.0 {
			minDur = *req.MinClipDuration
		}
		if req.MaxClipDuration != nil && *req.MaxClipDuration >= minDur {
			maxDur = *req.MaxClipDuration
		}
		if req.MaxClips > 0 {
			maxClips = req.MaxClips
		}
		if req.Mode != "" && req.Mode != "clips" {
			contentMode = req.Mode
		}
	}
	if minDur <= 0 {
		minDur = 18.0
	}
	if maxDur < minDur {
		maxDur = minDur + 30.0
	}
	if maxClips <= 0 {
		maxClips = 10
	}

	words := flattenWords(tp)
	totalDur := 0.0
	if tp != nil && tp.Duration > 0 {
		totalDur = tp.Duration
	}
	if len(words) > 0 && words[len(words)-1].End > totalDur {
		totalDur = words[len(words)-1].End + 0.5
	}
	if totalDur <= 0 {
		totalDur = 30.0
	}
	if totalDur < minDur*0.8 {
		return nil
	}

	if totalDur <= maxDur && totalDur >= 3.0 {
		relWords := sliceRelativeWords(words, 0, totalDur)
		txt := joinWordsText(relWords)
		peakRMS := maxRMSInRange(energy, 0, totalDur)
		motionScore := averageMotionInRange(motion, 0, totalDur)
		acousticPercent := math.Round(math.Min(100.0, math.Max(0.0, peakRMS*100.0))*10) / 10
		motionPercent := 50.0
		if motion != nil && len(motion.Points) > 0 {
			motionPercent = math.Round(math.Min(100.0, math.Max(0.0, motionScore*100.0))*10) / 10
		}
		triggers := ExtractSpeechTriggers(txt)
		climax := totalDur * 0.6
		summary := GenerateExplanationSummary(climax, acousticPercent, motionPercent, triggers)

		return []CandidateWindow{
			{
				StartSec:   0,
				EndSec:     math.Round(totalDur*100) / 100,
				ClimaxSec:  climax,
				ViralScore: 94.0,
				Tier:       "S",
				Category:   "highlight_full",
				Reasoning:  summary,
				Words:      relWords,
				RawText:    txt,
				Explanation: models.ViralExplanation{
					AcousticEnergyPercent: acousticPercent,
					VisualMotionPercent:   motionPercent,
					SpeechTriggers:        triggers,
					ExplanationSummary:    summary,
				},
			},
		}
	}

	w := resolveModeWeights(contentMode)

	// Escalas dinâmicas (Curta, Média e Longa) dentro de [minDur, maxDur]
	span := math.Max(4.0, maxDur-minDur)
	scales := []float64{
		math.Round((minDur+span*0.15)*10) / 10,
		math.Round((minDur+span*0.50)*10) / 10,
		math.Round((minDur+span*0.88)*10) / 10,
	}

	var rawCandidates []CandidateWindow

	for anchor := minDur * 0.55; anchor <= totalDur-3.5; anchor += stepSec {
		var bestForAnchor *CandidateWindow

		for _, targetDur := range scales {
			rawStart := math.Max(0, anchor-(targetDur*w.leadIn))
			rawEnd := math.Min(totalDur, rawStart+targetDur)
			if rawEnd-rawStart < minDur {
				rawStart = math.Max(0, rawEnd-minDur)
			}

			snappedStart, snappedEnd := snapBoundaries(words, rawStart, rawEnd, minDur, maxDur, totalDur)
			windowWords := sliceWordsInRange(words, snappedStart, snappedEnd)

			// Remove silêncio morto nas extremidades se a fala começar muito depois ou terminar muito antes
			if len(windowWords) >= 3 {
				firstW := windowWords[0].Start
				lastW := windowWords[len(windowWords)-1].End
				if firstW-snappedStart > 2.8 && (snappedEnd-(firstW-0.6)) >= minDur {
					snappedStart = math.Max(0, firstW-0.6)
				}
				if snappedEnd-lastW > 2.8 && ((lastW+0.9)-snappedStart) >= minDur {
					snappedEnd = math.Min(totalDur, lastW+0.9)
				}
			}

			clipDur := math.Max(1.0, snappedEnd-snappedStart)
			rmsScore := averageRMSInRange(energy, snappedStart, snappedEnd)
			peakRMS := maxRMSInRange(energy, anchor-3.0, anchor+3.0)
			motionScore := averageMotionInRange(motion, snappedStart, snappedEnd)

			rawText := joinWordsText(windowWords)
			wps := float64(len(windowWords)) / clipDur

			actCount := len(actionKeywordsRegex.FindAllString(rawText, -1))
			emoCount := len(emotionKeywordsRegex.FindAllString(rawText, -1))
			humCount := len(humorKeywordsRegex.FindAllString(rawText, -1))
			stoCount := len(storyKeywordsRegex.FindAllString(rawText, -1))
			hookCount := len(hookKeywordsRegex.FindAllString(rawText, -1))

			score := 40.0
			score += peakRMS * w.peakRMS
			score += rmsScore * w.avgRMS
			score += motionScore * w.motion
			score += math.Min(w.speech, wps*3.6)

			kwBonus := float64(actCount)*w.action +
				float64(emoCount)*w.emotion +
				float64(humCount)*w.humor +
				float64(stoCount)*w.story
			score += math.Min(20.0, kwBonus)

			if cfg.HookBonusEnabled && hookCount > 0 {
				score += w.hook
			}

			// Penaliza janelas com "barriga" de silêncio (fala esparsa para janelas longas)
			if len(windowWords) > 0 {
				spokenSpan := windowWords[len(windowWords)-1].End - windowWords[0].Start
				coverage := spokenSpan / clipDur
				if coverage < 0.45 && peakRMS < 0.75 {
					score -= (0.45 - coverage) * 14.0
				}
			}

			score = math.Min(99.5, math.Max(15.0, math.Round(score*10)/10))

			tier := "B"
			if score >= cfg.TierSThreshold {
				tier = "S"
			} else if score >= cfg.TierAThreshold {
				tier = "A"
			}

			cat, reason := describeCandidateReason(peakRMS, motionScore, wps, actCount, emoCount, humCount, stoCount)

			acousticPercent := math.Round(math.Min(100.0, math.Max(0.0, peakRMS*100.0))*10) / 10
			motionPercent := 50.0
			if motion != nil && len(motion.Points) > 0 {
				motionPercent = math.Round(math.Min(100.0, math.Max(0.0, motionScore*100.0))*10) / 10
			}
			triggers := ExtractSpeechTriggers(rawText)
			summary := GenerateExplanationSummary(anchor, acousticPercent, motionPercent, triggers)
			if reason == "" {
				reason = summary
			}

			cand := CandidateWindow{
				StartSec:   math.Round(snappedStart*100) / 100,
				EndSec:     math.Round(snappedEnd*100) / 100,
				ClimaxSec:  math.Round(math.Max(1.0, anchor-snappedStart)*100) / 100,
				ViralScore: score,
				Tier:       tier,
				Category:   cat,
				Reasoning:  reason,
				Words:      sliceRelativeWords(words, snappedStart, snappedEnd),
				RawText:    rawText,
				Explanation: models.ViralExplanation{
					AcousticEnergyPercent: acousticPercent,
					VisualMotionPercent:   motionPercent,
					SpeechTriggers:        triggers,
					ExplanationSummary:    summary,
				},
			}

			if bestForAnchor == nil || cand.ViralScore > bestForAnchor.ViralScore {
				bestForAnchor = &cand
			}
		}

		if bestForAnchor != nil {
			rawCandidates = append(rawCandidates, *bestForAnchor)
		}
	}

	sort.Slice(rawCandidates, func(i, j int) bool {
		return rawCandidates[i].ViralScore > rawCandidates[j].ViralScore
	})

	maxOverlap := cfg.MaxOverlapRatio
	if maxOverlap <= 0 {
		maxOverlap = 0.15
	}

	// Extrai até 2x maxClips pré-candidatos para que a LLM possa julgar, descartar falsos positivos e reordenar
	poolTarget := maxClips * 2
	if poolTarget > 16 {
		poolTarget = 16
	}
	if poolTarget < maxClips {
		poolTarget = maxClips
	}

	var selected []CandidateWindow
	for _, cand := range rawCandidates {
		if len(selected) >= poolTarget {
			break
		}
		overlaps := false
		for _, sel := range selected {
			if temporalIoU(cand.StartSec, cand.EndSec, sel.StartSec, sel.EndSec) > maxOverlap {
				overlaps = true
				break
			}
		}
		if !overlaps {
			selected = append(selected, cand)
		}
	}

	return selected
}

func ExtractSpeechTriggers(rawText string) []string {
	seen := make(map[string]bool)
	triggers := make([]string, 0)

	addMatches := func(re *regexp.Regexp) {
		matches := re.FindAllString(rawText, -1)
		for _, m := range matches {
			norm := strings.ToLower(strings.TrimSpace(m))
			if norm != "" && !seen[norm] {
				seen[norm] = true
				triggers = append(triggers, norm)
			}
		}
	}

	addMatches(actionKeywordsRegex)
	addMatches(emotionKeywordsRegex)
	addMatches(humorKeywordsRegex)
	addMatches(storyKeywordsRegex)
	addMatches(hookKeywordsRegex)

	return triggers
}

func GenerateExplanationSummary(anchor float64, acousticPercent, motionPercent float64, triggers []string) string {
	anchorMin := int(anchor) / 60
	anchorSec := int(anchor) % 60

	if len(triggers) > 0 {
		sampleTriggers := triggers
		if len(sampleTriggers) > 3 {
			sampleTriggers = sampleTriggers[:3]
		}
		triggerStr := strings.Join(sampleTriggers, ", ")
		if acousticPercent >= 75.0 && motionPercent >= 60.0 {
			return fmt.Sprintf("Momento de alta tensão aos %02d:%02d: pico acústico (%.0f%%) combinado com intensa movimentação (%.0f%%) e gatilhos (%s).", anchorMin, anchorSec, acousticPercent, motionPercent, triggerStr)
		}
		return fmt.Sprintf("Jogada decisiva aos %02d:%02d com gatilhos de destaque (%s) e pico acústico de %.0f%%.", anchorMin, anchorSec, triggerStr, acousticPercent)
	}

	if acousticPercent >= 80.0 && motionPercent >= 65.0 {
		return fmt.Sprintf("Momento de alta tensão aos %02d:%02d: pico acústico (%.0f%%) combinado com intensa movimentação de gameplay (%.0f%%).", anchorMin, anchorSec, acousticPercent, motionPercent)
	}
	if acousticPercent >= 80.0 {
		return fmt.Sprintf("Pico acústico expressivo (%.0f%%) aos %02d:%02d indicando reação vocal intensa.", acousticPercent, anchorMin, anchorSec)
	}
	return fmt.Sprintf("Destaque aos %02d:%02d com pico acústico de %.0f%% e movimentação visual de %.0f%%.", anchorMin, anchorSec, acousticPercent, motionPercent)
}

func describeCandidateReason(peakRMS, motion, wps float64, act, emo, hum, sto int) (string, string) {
	if hum > 0 && emo > 0 {
		return "humor_reaction", fmt.Sprintf("Reação de humor/surpresa (%d gatilhos) + pico vocal %.0f%%.", hum+emo, peakRMS*100)
	}
	if sto > 0 && wps >= 2.2 {
		return "story_highlight", fmt.Sprintf("Narrativa/história densa (%.1f pal/s) + %d gatilhos de retenção.", wps, sto)
	}
	if act > 0 {
		return "clutch_moment", fmt.Sprintf("Jogada/ação detectada (%d gatilhos) + pico acústico %.0f%% + movimento %.0f%%.", act+emo, peakRMS*100, motion*100)
	}
	if emo > 0 {
		return "hype_reaction", fmt.Sprintf("Pico emocional (%d gatilhos) + energia vocal %.0f%%.", emo, peakRMS*100)
	}
	return "gaming_action", fmt.Sprintf("Pico acústico RMS (%.0f%%) + movimento visual (%.0f%%) + %.1f pal/s.", peakRMS*100, motion*100, wps)
}

func BuildClipDataFromCandidate(jobID, liveTitle, rawVideoURL string, idx int, cand CandidateWindow, meta models.ClipMetadata, facecam *models.FacecamBox) models.ClipData {
	prefix := jobID
	if len(prefix) > 8 {
		prefix = prefix[:8]
	}
	clipID := fmt.Sprintf("clip_%s_%03d", prefix, idx+1)
	dur := math.Round((cand.EndSec-cand.StartSec)*100) / 100

	var effects []models.VisualEffectItem
	if cand.Tier == "S" && cand.ClimaxSec > 1.0 && cand.ClimaxSec < dur-1.0 {
		effects = append(effects, models.VisualEffectItem{
			ID:       fmt.Sprintf("eff_auto_%d", idx+1),
			Type:     "color-grade",
			Name:     "Realce de Clímax",
			StartSec: math.Max(0, cand.ClimaxSec-1.5),
			EndSec:   math.Min(dur, cand.ClimaxSec+2.5),
		})
	} else {
		effects = []models.VisualEffectItem{}
	}

	hasFc := facecam != nil && facecam.Width > 0 && facecam.Height > 0
	layout := "standard"
	if hasFc {
		layout = "split_gameplay_facecam"
	}

	exp := cand.Explanation
	if exp.SpeechTriggers == nil {
		exp.SpeechTriggers = []string{}
	}
	if exp.ExplanationSummary == "" {
		exp.ExplanationSummary = meta.Description
	}

	return models.ClipData{
		ClipID:         clipID,
		JobID:          jobID,
		LiveTitle:      liveTitle,
		CreatedAt:      float64(time.Now().Unix()),
		Tier:           cand.Tier,
		ViralScore:     cand.ViralScore,
		StartSec:       cand.StartSec,
		EndSec:         cand.EndSec,
		DurationSec:    dur,
		RawVideoURL:    rawVideoURL,
		Metadata:       meta,
		Explanation:    exp,
		Tracking: models.TrackingData{
			HasFacecam: hasFc,
			LayoutType: layout,
			Facecam:    facecam,
			FacecamBox: facecam,
		},
		Captions: cand.Words,
		Effects:  effects,
	}
}

func FlattenTranscriptWords(tp *models.TranscriptPayload) []models.CaptionWord {
	return flattenWords(tp)
}

func SliceRelativeWords(words []models.CaptionWord, start, end float64) []models.CaptionWord {
	return sliceRelativeWords(words, start, end)
}

func JoinWordsText(words []models.CaptionWord) string {
	return joinWordsText(words)
}

func flattenWords(tp *models.TranscriptPayload) []models.CaptionWord {
	if tp == nil {
		return nil
	}
	if len(tp.Words) > 0 {
		return tp.Words
	}
	var out []models.CaptionWord
	for _, seg := range tp.Segments {
		out = append(out, seg.Words...)
	}
	return out
}

func snapBoundaries(words []models.CaptionWord, start, end, minDur, maxDur, totalDur float64) (float64, float64) {
	if len(words) == 0 {
		return start, end
	}
	bestStart := start
	for i := 1; i < len(words); i++ {
		w := words[i]
		prev := words[i-1]
		if math.Abs(w.Start-start) <= 3.5 {
			gap := w.Start - prev.End
			if gap >= 0.35 || strings.HasSuffix(prev.Text, ".") || strings.HasSuffix(prev.Text, "!") || strings.HasSuffix(prev.Text, "?") {
				bestStart = w.Start
				break
			}
		}
	}
	bestEnd := end
	for i := 0; i < len(words)-1; i++ {
		w := words[i]
		next := words[i+1]
		if math.Abs(w.End-end) <= 3.5 {
			gap := next.Start - w.End
			if gap >= 0.35 || strings.HasSuffix(w.Text, ".") || strings.HasSuffix(w.Text, "!") || strings.HasSuffix(w.Text, "?") {
				bestEnd = w.End
				break
			}
		}
	}
	if bestEnd-bestStart < minDur {
		bestEnd = math.Min(totalDur, bestStart+minDur)
	}
	if bestEnd-bestStart > maxDur {
		bestEnd = bestStart + maxDur
	}
	return bestStart, bestEnd
}

func temporalIoU(s1, e1, s2, e2 float64) float64 {
	interStart := math.Max(s1, s2)
	interEnd := math.Min(e1, e2)
	if interEnd <= interStart {
		return 0
	}
	inter := interEnd - interStart
	union := (e1 - s1) + (e2 - s2) - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}

func sliceWordsInRange(words []models.CaptionWord, start, end float64) []models.CaptionWord {
	var res []models.CaptionWord
	for _, w := range words {
		if w.End > start+0.04 && w.Start < end-0.04 {
			res = append(res, w)
		}
	}
	return res
}

func sliceRelativeWords(words []models.CaptionWord, start, end float64) []models.CaptionWord {
	var res []models.CaptionWord
	for _, w := range words {
		if w.End > start+0.04 && w.Start < end-0.04 {
			ws := math.Round(math.Max(0, w.Start-start)*1000) / 1000
			we := math.Round(math.Max(ws+0.08, w.End-start)*1000) / 1000
			res = append(res, models.CaptionWord{
				Text:    w.Text,
				Start:   ws,
				End:     we,
				Speaker: w.Speaker,
			})
		}
	}
	if len(res) == 0 {
		return []models.CaptionWord{}
	}
	return res
}

func joinWordsText(words []models.CaptionWord) string {
	parts := make([]string, 0, len(words))
	for _, w := range words {
		if t := strings.TrimSpace(w.Text); t != "" {
			parts = append(parts, t)
		}
	}
	return strings.Join(parts, " ")
}

func averageRMSInRange(m *models.AudioEnergyMap, start, end float64) float64 {
	if m == nil || len(m.Points) == 0 {
		return 0.55
	}
	var sum float64
	var cnt int
	for _, p := range m.Points {
		if p.Time >= start && p.Time <= end {
			sum += p.RMS
			cnt++
		}
	}
	if cnt == 0 {
		return m.MeanRMS
	}
	return sum / float64(cnt)
}

func maxRMSInRange(m *models.AudioEnergyMap, start, end float64) float64 {
	if m == nil || len(m.Points) == 0 {
		return 0.75
	}
	var maxV float64
	for _, p := range m.Points {
		if p.Time >= start && p.Time <= end && p.RMS > maxV {
			maxV = p.RMS
		}
	}
	if maxV == 0 {
		return m.MeanRMS
	}
	return maxV
}

func averageMotionInRange(m *models.VisualMotionMap, start, end float64) float64 {
	if m == nil || len(m.Points) == 0 {
		return 0.5
	}
	var sum float64
	var cnt int
	for _, p := range m.Points {
		if p.Time >= start && p.Time <= end {
			sum += p.Motion
			cnt++
		}
	}
	if cnt == 0 {
		return m.MeanMotion
	}
	return sum / float64(cnt)
}
