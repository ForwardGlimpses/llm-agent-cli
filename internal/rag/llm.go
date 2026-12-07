package rag

import (
	"context"
	"fmt"
	"strings"

	"github.com/openai/openai-go"

	"agentcli/internal/llm"
)

// LLMGenerator calls an OpenAI-compatible chat model with a grounded prompt.
type LLMGenerator struct {
	Client *llm.Client
	System string
}

// Generate implements Generator.
func (g *LLMGenerator) Generate(ctx context.Context, req GenerateRequest) (string, error) {
	if g.Client == nil {
		return "", fmt.Errorf("rag: llm client is nil")
	}
	system := g.System
	if strings.TrimSpace(system) == "" {
		system = "你是一个企业知识库助手。只根据给定的编号资料回答；每个事实后必须用 [n] 标注来源编号。" +
			"如果资料不足，直接回答“无法从知识库回答该问题”，不要编造。"
	}
	var b strings.Builder
	b.WriteString("编号资料：\n\n")
	b.WriteString(FormatContexts(req.Contexts))
	b.WriteString("\n问题：")
	b.WriteString(req.Question)
	if req.Feedback != "" {
		b.WriteString("\n\n上一次回答不合格：")
		b.WriteString(req.Feedback)
	}
	b.WriteString("\n请用中文回答，事实后附 [n] 引用。")
	res, err := g.Client.Stream(ctx, llm.StreamOptions{
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.SystemMessage(system),
			openai.UserMessage(b.String()),
		},
	})
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(res.Content), nil
}
