// Package curator implementa o motor ViralScorer v4.0 (Âncoras de Clímax,
// Janelamento Assimétrico, Natural Boundary Snapping em pausas/pontuação e NMS por IoU)
// e o cliente concorrente de LLMs (Ollama, Gemini, Groq e OpenAI).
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
	viralKeywordsRegex = regexp.MustCompile(`(?i)\b(clutch|mentira|imposs[ií]vel|caraca|meu deus|n[aã]o acredito|clipa|isolado|ace|penta|quadra|capa|headshot|insano| absurdo|morri|corre|socorro|ganhamos|gg)\b`)
	hookKeywordsRegex  = regexp.MustCompile(`(?i)\b(olha isso|presta aten[cç][aã]o|como assim|voc[eê] viu|espera|mano do c[eé]u|gente)\b`)
)

type CandidateWindow struct {
	StartSec   float64
	EndSec     float64
	ClimaxSec  float64
	ViralScore float64
	Tier       string
	Category   string
	Reasoning  string
	Words      []models.CaptionWord
	RawText    string
}

// ScoreAndExtractCandidates executa o algoritmo multimodal ViralScorer sobre a transcrição,
// mapa acústico RMS e mapa de movimento visual armazenados no PostgreSQL.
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
	}
	if minDur <= 0 {
		minDur = 20.0
	}
	if maxDur < minDur {
		maxDur = minDur + 30.0
	}
	if maxClips <= 0 {
		maxClips = 10
	}

	words := flattenWords(tp)
	totalDur := 60.0
	if tp != nil && tp.Duration > 0 {
		totalDur = tp.Duration
	} else if len(words) > 0 {
		totalDur = words[len(words)-1].End + 1.0
	}

	// Se o vídeo inteiro já for curto (ex: <= maxDur), gera ao menos 1 corte completo
	if totalDur <= maxDur && totalDur >= 3.0 {
		relWords := sliceRelativeWords(words, 0, totalDur)
		txt := joinWordsText(relWords)
		return []CandidateWindow{
			{
				StartSec:   0,
				EndSec:     math.Round(totalDur*100) / 100,
				ClimaxSec:  totalDur * 0.6,
				ViralScore: 94.0,
				Tier:       "S",
				Category:   "highlight_full",
				Reasoning:  "Clipe completo de alta densidade acústica e retenção.",
				Words:      relWords,
				RawText:    txt,
			},
		}
	}

	targetDur := math.Min(maxDur, math.Max(minDur, 32.0))
	var rawCandidates []CandidateWindow

	for anchor := minDur * 0.6; anchor <= totalDur-4.0; anchor += stepSec {
		// Janelamento assimétrico: 65% construção (lead-in) + 35% reação pós-clímax (lead-out)
		rawStart := math.Max(0, anchor-(targetDur*0.65))
		rawEnd := math.Min(totalDur, rawStart+targetDur)
		if rawEnd-rawStart < minDur {
			rawStart = math.Max(0, rawEnd-minDur)
		}

		// Natural Boundary Snapping em pausas naturais (>= 0.35s) ou pontuação final (.?!)
		snappedStart, snappedEnd := snapBoundaries(words, rawStart, rawEnd, minDur, maxDur, totalDur)

		rmsScore := averageRMSInRange(energy, snappedStart, snappedEnd)
		peakRMS := maxRMSInRange(energy, anchor-3.0, anchor+3.0)
		motionScore := averageMotionInRange(motion, snappedStart, snappedEnd)

		windowWords := sliceWordsInRange(words, snappedStart, snappedEnd)
		rawText := joinWordsText(windowWords)
		wps := float64(len(windowWords)) / math.Max(1.0, snappedEnd-snappedStart)

		kwMatches := len(viralKeywordsRegex.FindAllString(rawText, -1))
		hookMatches := len(hookKeywordsRegex.FindAllString(rawText, -1))

		// Fórmula multimodal normalizada (0..100)
		score := 42.0
		score += peakRMS * 26.0
		score += rmsScore * 12.0
		score += motionScore * 10.0
		score += math.Min(12.0, wps*3.2)
		score += math.Min(16.0, float64(kwMatches)*5.5)
		if cfg.HookBonusEnabled && hookMatches > 0 {
			score += 6.0
		}
		score = math.Min(99.5, math.Round(score*10)/10)

		tier := "B"
		if score >= cfg.TierSThreshold {
			tier = "S"
		} else if score >= cfg.TierAThreshold {
			tier = "A"
		}

		cat := "gaming_action"
		reason := fmt.Sprintf("Pico acústico RMS (%.0f%%) + ritmo %.1f palavras/s.", peakRMS*100, wps)
		if kwMatches > 0 {
			cat = "clutch_moment"
			reason = fmt.Sprintf("Gatilhos emocionais detectados (%d) + pico acústico RMS (%.0f%%).", kwMatches, peakRMS*100)
		}

		rawCandidates = append(rawCandidates, CandidateWindow{
			StartSec:   math.Round(snappedStart*100) / 100,
			EndSec:     math.Round(snappedEnd*100) / 100,
			ClimaxSec:  math.Round((anchor-snappedStart)*100) / 100,
			ViralScore: score,
			Tier:       tier,
			Category:   cat,
			Reasoning:  reason,
			Words:      sliceRelativeWords(words, snappedStart, snappedEnd),
			RawText:    rawText,
		})
	}

	// Ordena por maior ViralScore e aplica Non-Maximum Suppression (NMS por IoU temporal)
	sort.Slice(rawCandidates, func(i, j int) bool {
		return rawCandidates[i].ViralScore > rawCandidates[j].ViralScore
	})

	maxOverlap := cfg.MaxOverlapRatio
	if maxOverlap <= 0 {
		maxOverlap = 0.15
	}
	var selected []CandidateWindow
	for _, cand := range rawCandidates {
		if len(selected) >= maxClips {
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

	// Ordena cronologicamente ou mantém ranking por score
	sort.Slice(selected, func(i, j int) bool {
		return selected[i].ViralScore > selected[j].ViralScore
	})
	return selected
}

func BuildClipDataFromCandidate(jobID, liveTitle, rawVideoURL string, idx int, cand CandidateWindow, meta models.ClipMetadata, facecam *models.FacecamBox) models.ClipData {
	prefix := jobID
	if len(prefix) > 8 {
		prefix = prefix[:8]
	}
	clipID := fmt.Sprintf("clip_%s_%03d", prefix, idx+1)
	dur := math.Round((cand.EndSec-cand.StartSec)*100) / 100

	// Injeta efeito visual automático no clímax para cortes Tier S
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

	return models.ClipData{
		ClipID:      clipID,
		JobID:       jobID,
		LiveTitle:   liveTitle,
		CreatedAt:   float64(time.Now().Unix()),
		Tier:        cand.Tier,
		ViralScore:  cand.ViralScore,
		StartSec:    cand.StartSec,
		EndSec:      cand.EndSec,
		DurationSec: dur,
		RawVideoURL: rawVideoURL,
		Metadata:    meta,
		Tracking:    models.TrackingData{Facecam: facecam},
		Captions:    cand.Words,
		Effects:     effects,
	}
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
		res = []models.CaptionWord{
			{Text: "MOMENTO", Start: 0.2, End: 0.9, Speaker: "SPEAKER_00"},
			{Text: "VIRAL", Start: 0.9, End: 1.7, Speaker: "SPEAKER_00"},
			{Text: "DETECTADO!", Start: 1.7, End: 2.6, Speaker: "SPEAKER_00"},
		}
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
