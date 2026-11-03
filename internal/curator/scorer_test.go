package curator

import (
	"testing"

	"github.com/pedro/go-niceclip-pkg/models"
)

func TestScoreAndExtractCandidates(t *testing.T) {
	tp := &models.TranscriptPayload{
		Language: "pt",
		Duration: 90.0,
		Words: []models.CaptionWord{
			{Text: "Olha", Start: 20.0, End: 20.5},
			{Text: "esse", Start: 20.5, End: 21.0},
			{Text: "clutch", Start: 21.0, End: 21.6},
			{Text: "impossível", Start: 21.6, End: 22.4},
			{Text: "meu", Start: 22.4, End: 22.8},
			{Text: "Deus!", Start: 22.8, End: 23.5},
		},
	}
	energy := &models.AudioEnergyMap{
		WindowSec: 0.5,
		MeanRMS:   0.3,
		MaxRMS:    1.0,
		Points: []models.AudioEnergyPoint{
			{Time: 10.0, RMS: 0.2},
			{Time: 22.0, RMS: 1.0},
			{Time: 50.0, RMS: 0.25},
		},
	}
	cfg := models.DefaultSystemConfig().Curator
	cands := ScoreAndExtractCandidates(tp, energy, nil, cfg, nil)
	if len(cands) == 0 {
		t.Fatalf("esperava ao menos 1 candidato viral")
	}
	if cands[0].Tier != "S" {
		t.Fatalf("esperava candidato topo Tier S, obtido %s (score=%.1f)", cands[0].Tier, cands[0].ViralScore)
	}

	// Verifica geração correta de ViralExplanation
	exp := cands[0].Explanation
	if exp.AcousticEnergyPercent <= 0 {
		t.Errorf("AcousticEnergyPercent deve ser maior que 0, obtido %.1f", exp.AcousticEnergyPercent)
	}
	if exp.VisualMotionPercent != 50.0 {
		t.Errorf("VisualMotionPercent deve ser 50.0%% por padrão quando motion map for nil, obtido %.1f", exp.VisualMotionPercent)
	}
	if exp.SpeechTriggers == nil {
		t.Fatalf("SpeechTriggers não pode ser nil")
	}
	if len(exp.SpeechTriggers) == 0 {
		t.Errorf("Esperava ao menos 1 SpeechTrigger detectado (clutch/impossível/meu deus)")
	}
	if exp.ExplanationSummary == "" {
		t.Errorf("ExplanationSummary não pode ser vazio")
	}

	// Verifica BuildClipDataFromCandidate
	meta := models.ClipMetadata{
		Title:       "Destaque 01",
		Description: exp.ExplanationSummary,
		Hashtags:    []string{"#shorts"},
	}
	clip := BuildClipDataFromCandidate("job_test_123", "Live Gameplay", "http://localhost:8000/media/test.mp4", 0, cands[0], meta, nil)
	if clip.Explanation.AcousticEnergyPercent != exp.AcousticEnergyPercent {
		t.Errorf("ClipData.Explanation deve coincidir com CandidateWindow.Explanation")
	}
	if clip.Explanation.SpeechTriggers == nil {
		t.Errorf("ClipData.Explanation.SpeechTriggers não pode ser nil")
	}
}

func TestFallbackMetadataFactualTitles(t *testing.T) {
	cand := CandidateWindow{
		StartSec:   15.0,
		EndSec:     45.0,
		ViralScore: 92.5,
		Tier:       "S",
		Category:   "gaming_action",
		Explanation: models.ViralExplanation{
			AcousticEnergyPercent: 88.0,
			VisualMotionPercent:   65.0,
			SpeechTriggers:        []string{"clutch"},
			ExplanationSummary:    "Momento de alta tensão aos 00:25: pico acústico (88%) e movimentação (65%).",
		},
	}

	meta := fallbackMetadata(0, cand, nil)
	expectedTitle := "Destaque 01 • [00:15 - 00:45]"
	if meta.Title != expectedTitle {
		t.Errorf("Esperado título factual '%s', obtido '%s'", expectedTitle, meta.Title)
	}
	if meta.Description == "" || meta.Description == "MOMENTO INSANO NA LIVE" {
		t.Errorf("Descrição clickbait indesejada: %s", meta.Description)
	}
}

func TestExtractSpeechTriggers(t *testing.T) {
	text := "Olha esse clutch inacreditável, matei e dei headshot no cara! Que clutch insano!"
	triggers := ExtractSpeechTriggers(text)
	if triggers == nil {
		t.Fatalf("ExtractSpeechTriggers não pode retornar nil")
	}
	if len(triggers) == 0 {
		t.Fatalf("Esperava encontrar triggers na frase de teste")
	}
	seen := make(map[string]bool)
	for _, tr := range triggers {
		if seen[tr] {
			t.Errorf("Trigger duplicado encontrado: %s", tr)
		}
		seen[tr] = true
	}
}

