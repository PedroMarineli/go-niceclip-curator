package main

import (
	"encoding/json"
	"fmt"
	"log"
	"math"
	"net/http"
	"os"
	"time"

	"github.com/pedro/go-niceclip-curator/internal/curator"
	"github.com/pedro/go-niceclip-pkg/broker"
	"github.com/pedro/go-niceclip-pkg/models"
	"github.com/pedro/go-niceclip-pkg/store"
)

type CuratorService struct {
	store  *store.Store
	broker *broker.Broker
}

func main() {
	st := store.NewStore(os.Getenv("DATA_DIR"))
	br := broker.NewBroker(os.Getenv("REDIS_ADDR"))
	br.StartHeartbeat("curator")

	svc := &CuratorService{
		store:  st,
		broker: br,
	}

	// Inicia worker loop consumindo a fila Redis niceclip:queue:curate
	go svc.runQueueWorker()

	port := os.Getenv("PORT")
	if port == "" {
		port = "8002"
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/health/live", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]string{"status": "alive", "service": "go-niceclip-curator"})
	})
	mux.HandleFunc("/internal/curate", svc.handleInternalCurate)

	log.Printf("🧠 go-niceclip-curator v4.1 ativo (Fila Redis: %s | HTTP: :%s)", broker.QueueCurate, port)
	if err := http.ListenAndServe("0.0.0.0:"+port, mux); err != nil {
		log.Fatalf("Erro fatal no go-niceclip-curator: %v", err)
	}
}

func (s *CuratorService) runQueueWorker() {
	for {
		qm, err := s.broker.Pop(broker.QueueCurate, 5)
		if err != nil || qm == nil {
			continue
		}
		jobID := qm.JobID
		var timeOffsetSec float64
		if v, ok := qm.Payload["time_offset_sec"].(float64); ok {
			timeOffsetSec = v
		}

		log.Printf("[curator] Iniciando curadoria viral para o job %s (offset=%.1fs)...", jobID, timeOffsetSec)
		if _, err := s.CurateJobWithOffset(jobID, timeOffsetSec, qm.Payload); err != nil {
			log.Printf("[curator] Erro ao curar job %s: %v", jobID, err)
		}
	}
}

func (s *CuratorService) CurateJob(jobID string) ([]models.ClipData, error) {
	return s.CurateJobWithOffset(jobID, 0, nil)
}

func (s *CuratorService) CurateJobWithOffset(jobID string, timeOffsetSec float64, payload map[string]interface{}) ([]models.ClipData, error) {
	// Recarrega do PostgreSQL para garantir dados consistentes
	s.store.LoadFromDisk()
	job, ok := s.store.GetJob(jobID)
	if !ok {
		return nil, fmt.Errorf("job %s não encontrado no PostgreSQL", jobID)
	}

	if job.Status == models.StatusFailed {
		log.Printf("[curator] Job %s com status %s — descartando curadoria.", jobID, job.Status)
		return nil, nil
	}

	// Resolve transcrição específica se enviada via payload Redis
	transcript := job.Transcript
	if payload != nil {
		if tRaw, ok := payload["transcript"]; ok && tRaw != nil {
			if b, err := json.Marshal(tRaw); err == nil {
				var t models.TranscriptPayload
				if errU := json.Unmarshal(b, &t); errU == nil && len(t.Segments) > 0 {
					transcript = &t
				}
			}
		}
	}

	visualMotion := job.VisualMotion
	if payload != nil {
		if mRaw, ok := payload["motion_map"]; ok && mRaw != nil {
			if b, err := json.Marshal(mRaw); err == nil {
				var m models.VisualMotionMap
				if errU := json.Unmarshal(b, &m); errU == nil && len(m.Points) > 0 {
					visualMotion = &m
				}
			}
		}
	}
	facecamBox := job.FacecamBox
	if payload != nil {
		if fRaw, ok := payload["facecam_box"]; ok && fRaw != nil {
			if b, err := json.Marshal(fRaw); err == nil {
				var fb models.FacecamBox
				if errU := json.Unmarshal(b, &fb); errU == nil && fb.Width > 0 {
					facecamBox = &fb
				}
			}
		}
	}

	ev1 := models.NewProgressEvent(jobID, models.StatusScoring, 78.0, "🔴 ViralScorer Multi-Escala", "Analisando janelas dinâmicas (curta/média/longa), gatilhos e reação Facecam...")
	s.store.UpdateJobProgress(ev1)
	s.broker.PublishProgress(ev1)

	sysCfg := s.store.GetConfig()
	cands := curator.ScoreAndExtractCandidates(transcript, job.AudioEnergy, visualMotion, sysCfg.Curator, job.RequestConfig)

	genCopy := true
	maxClips := sysCfg.Curator.MaxClips
	if maxClips <= 0 {
		maxClips = 10
	}
	if job.RequestConfig != nil {
		genCopy = job.RequestConfig.GenerateCopywriting
		if job.RequestConfig.MaxClips > 0 {
			maxClips = job.RequestConfig.MaxClips
		}
	}

	// Etapa 3A: Story & Humor Hunter (descobre momentos de ouro sem grito lendo a transcrição com a LLM)
	storyMoments := curator.DiscoverSemanticMoments(transcript, sysCfg.LLM, sysCfg.Curator, genCopy)
	if len(storyMoments) > 0 {
		cands = append(cands, storyMoments...)
	}

	ev2 := models.NewProgressEvent(jobID, models.StatusScoring, 88.0, "🔴 Diretor de Corte IA", fmt.Sprintf("Avaliando semântica, Smart Trim e títulos para %d pré-candidatos...", len(cands)))
	s.store.UpdateJobProgress(ev2)
	s.broker.PublishProgress(ev2)

	allWords := curator.FlattenTranscriptWords(transcript)
	cands, metas := curator.DirectAndCurateCandidates(cands, allWords, sysCfg.LLM, sysCfg.Curator, maxClips, genCopy)

	rawURL := job.RawVideoURL
	clips := make([]models.ClipData, 0, len(cands))
	for i, c := range cands {
		if timeOffsetSec > 0 {
			c.StartSec = math.Round((c.StartSec+timeOffsetSec)*100) / 100
			c.EndSec = math.Round((c.EndSec+timeOffsetSec)*100) / 100
		}
		clip := curator.BuildClipDataFromCandidate(job.JobID, job.VideoTitle, rawURL, i, c, metas[i], facecamBox)
		clips = append(clips, clip)
	}

	job.Status = models.StatusCompleted
	job.Progress = 100.0
	job.Stage = "Concluído"
	job.Message = fmt.Sprintf("%d cortes virais prontos no estúdio!", len(clips))
	job.Clips = clips
	job.UpdatedAt = float64(time.Now().Unix())
	s.store.UpsertJob(*job)

	evDone := models.NewProgressEvent(jobID, models.StatusCompleted, 100.0, "Concluído", job.Message)
	s.broker.PublishProgress(evDone)
	log.Printf("[curator] Job %s finalizado com %d cortes salvos no PostgreSQL!", jobID, len(clips))
	return clips, nil
}

func (s *CuratorService) handleInternalCurate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, `{"detail":"Method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		JobID string `json:"job_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.JobID == "" {
		http.Error(w, `{"detail":"job_id obrigatório"}`, http.StatusBadRequest)
		return
	}
	clips, err := s.CurateJob(req.JobID)
	if err != nil {
		http.Error(w, fmt.Sprintf(`{"detail":"%s"}`, err.Error()), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]interface{}{
		"success":     true,
		"job_id":      req.JobID,
		"clips_count": len(clips),
		"clips":       clips,
	})
}
