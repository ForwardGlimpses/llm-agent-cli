# syntax=docker/dockerfile:1
FROM golang:1.25-alpine AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
ARG VERSION=0.4.1
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath \
      -ldflags "-s -w -X agentcli/internal/version.Version=${VERSION}" \
      -o /out/agentsrv ./cmd/agentsrv
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath \
      -ldflags "-s -w -X agentcli/internal/version.Version=${VERSION}" \
      -o /out/mockllm ./cmd/mockllm

FROM alpine:3.20
RUN adduser -D -H -u 10001 app
COPY --from=build /out/agentsrv /usr/local/bin/agentsrv
COPY --from=build /out/mockllm /usr/local/bin/mockllm
USER app
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/agentsrv"]
CMD ["-addr", ":8080"]
