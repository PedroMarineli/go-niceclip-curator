# Multi-stage Dockerfile para go-niceclip-curator
FROM golang:1.27-alpine AS builder

WORKDIR /workspace
COPY go-niceclip-pkg ./go-niceclip-pkg
COPY go-niceclip-curator ./go-niceclip-curator

WORKDIR /workspace/go-niceclip-curator
RUN go test ./... -v
RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o /out/go-niceclip-curator ./cmd/curator

FROM alpine:3.25
RUN apk upgrade --no-cache && \
    apk add --no-cache ffmpeg ca-certificates tzdata && \
    addgroup -g 10001 -S niceclip && \
    adduser -u 10001 -S niceclip -G niceclip
WORKDIR /app
COPY --from=builder --chown=niceclip:niceclip /out/go-niceclip-curator /app/go-niceclip-curator
RUN mkdir -p /app/data && chown -R niceclip:niceclip /app

USER niceclip
EXPOSE 8002
ENTRYPOINT ["/app/go-niceclip-curator"]

