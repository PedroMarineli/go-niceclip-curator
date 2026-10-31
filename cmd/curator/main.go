package main

import (
	"encoding/json"
	"fmt"
	"log"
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

	log.Printf("🧠 go-niceclip-curator v4.0 ativo (Fila Redis: %s | HTTP: :%s)", broker.QueueCurate, port)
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
		log.Printf("[curator] Iniciando curadoria viral para o job %s...", jobID)
		if _, err := s.CurateJob(jobID); err != nil {
			log.Printf("[curator] Erro ao curar job %s: %v", jobID, err)
		}
	}
}

func (s *CuratorService) CurateJob(jobID string) ([]models.ClipData, error) {
	job, ok := s.store.GetJob(jobID)
	if !ok {
		return nil, fmt.Errorf("job %s não encontrado no PostgreSQL", jobID)
	}

	ev1 := models.NewProgressEvent(jobID, models.StatusScoring, 78.0, "ViralScorer Multimodal", "Executando detecção de clímax, boundary snapping e NMS IoU...")
	s.store.UpdateJobProgress(ev1)
	s.broker.PublishProgress(ev1)

	sysCfg := s.store.GetConfig()
	cands := curator.ScoreAndExtractCandidates(job.Transcript, job.AudioEnergy, job.VisualMotion, sysCfg.Curator, job.RequestConfig)

	ev2 := models.NewProgressEvent(jobID, models.StatusScoring, 88.0, "Copywriting LLM Paralelo", fmt.Sprintf("Gerando títulos e descrições em paralelo para %d cortes...", len(cands)))
	s.store.UpdateJobProgress(ev2)
	s.broker.PublishProgress(ev2)

	genCopy := true
	if job.RequestConfig != nil {
		genCopy = job.RequestConfig.GenerateCopywriting
	}
	metas := curator.GenerateCopywritingParallel(cands, sysCfg.LLM, genCopy)

	clips := make([]models.ClipData, 0, len(cands))
	for i, c := range cands {
		clip := curator.BuildClipDataFromCandidate(job.JobID, job.VideoTitle, job.RawVideoURL, i, c, metas[i], job.FacecamBox)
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
