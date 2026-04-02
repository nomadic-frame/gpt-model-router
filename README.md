# GPT-5.4 Model Router with Auto Cost Optimization

Intelligent routing layer that intercepts AI API requests, analyzes task complexity using lightweight embeddings, routes to the optimal model variant, and continuously learns from outcomes to optimize quality-per-dollar.

## Features

- **Automatic Task Classifier**: Analyzes queries and predicts optimal model variant with confidence scores
- **Cost-Performance Learning Loop**: Contextual bandit algorithm for continuous optimization
- **Multi-Provider Fallback Router**: Supports GPT-5.4, DeepSeek V4, and Anthropic Claude
- **Real-Time Budget Monitor & Alerts**: Track spend velocity with configurable alerts
- **Transparent Analytics Dashboard**: Web UI showing routing decisions and savings

## Quick Start

```bash
# Clone and setup
git clone <repo-url>
cd gpt-model-router
cp .env.example .env
# Edit .env with your API keys

# Run with Docker
docker-compose up -d

# Test the router
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer your-router-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "router-auto",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## Architecture

```
Client Request → Router Gateway → Task Classifier → Bandit Selector → Provider → Response
                      ↓                ↓                 ↓
              Decision Logger ← Outcome Logger ← Analytics
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `ROUTER_API_KEY` | Master API key for router | Yes |
| `DATABASE_URL` | PostgreSQL connection string | Yes |
| `REDIS_URL` | Redis connection string | No |
| `OPENAI_API_KEY` | OpenAI API key | Yes |
| `DEEPSEEK_API_KEY` | DeepSeek API key | No |
| `ANTHROPIC_API_KEY` | Anthropic API key | No |

## API

The router exposes an OpenAI-compatible API at `/v1/chat/completions`.

## License

MIT
