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
}
