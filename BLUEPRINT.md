# BLUEPRINT: GPT-5.4 Model Router with Auto Cost Optimization

**Project ID:** gpt-model-router  
**Based on Spec:** `/data/.openclaw/workspace/ventures/specs/gpt-5-model-router-spec.md`  
**Blueprin# BLUEPRINT: GPT-5.4 Model Router with Auto Cost Optimization

**Project ID:** gpt-model-router  
**Based on Spec:** `/data/.openclaw/workspace/ventures/specs/gpt-5-model-router-spec.md`  
**Blueprint Date:** 2026-03-26  
**Build Time:** 4-6 weeks  
**Target:** Series B+ SaaS companies ($20M-$300M ARR)  

---

## 1. ARCHITECTURE OVERVIEW

### Core Concept
Intelligent routing layer that intercepts AI API requests, analyzes task complexity using lightweight embeddings, routes to the optimal model variant (GPT-5.4 Standard/Thinking/Pro, DeepSeek V4, or Anthropic Claude), and continuously learns from outcomes to optimize quality-per-dollar.

### System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          CLIENT APPLICATION                                  │
│                     (Zero code changes required)                            │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ HTTP/HTTPS
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         ROUTER GATEWAY (FastAPI)                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐ │
│  │   Request    │  │   Task       │  │   Provider   │  │   Response       │ │
│  │   Validator  │  │   Classifier │  │   Selector   │  │   Formatter      │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────────┘ │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  GPT-5.4     │     │  DeepSeek V4 │     │  Anthropic   │
│  Provider    │     │  Provider    │     │  Provider    │
│              │     │              │     │              │
│  • Standard  │     │  • chat      │     │  • Claude    │
│  • Thinking  │     │  • reasoner  │     │  • Claude    │
│  • Pro       │     │              │     │    Opus      │
└──────────────┘     └──────────────┘     └──────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         LEARNING & ANALYTICS LAYER                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐ │
│  │   Outcome    │  │   Bandit     │  │   Budget     │  │   Analytics      │ │
│  │   Logger     │  │   Optimizer  │  │   Monitor    │  │   Aggregator     │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Technology Stack

| Layer | Technology |
|-------|-----------|
| Gateway | FastAPI + Uvicorn |
| Task Classification | sentence-transformers + scikit-learn |
| Learning Loop | Contextual Bandits (Vowpal Wabbit or LinUCB) |
| Database | PostgreSQL (decisions, outcomes) + Redis (caching) |
| Monitoring | Prometheus + Grafana |
| Dashboard | Next.js + Tailwind |
| Testing | pytest + httpx + pytest-asyncio |
| Deployment | Docker + Docker Compose |

### Data Flow

1. **Request Ingestion**: Client sends request to router endpoint (OpenAI-compatible format)
2. **Task Classification**: Embedding model extracts features → logistic regression predicts complexity → assigns confidence score
3. **Provider Selection**: Bandit algorithm selects optimal provider/variant based on:
   - Predicted task complexity
   - Historical success rates per provider for similar tasks
   - Current budget constraints
   - Cost-performance preference (set by user)
4. **Request Routing**: Call selected provider with original request
5. **Outcome Logging**: Record actual cost, latency, quality score (if available), and success flag
6. **Model Update**: Bandit algorithm updates selection probabilities based on outcome
7. **Response Return**: Normalize and return provider response to client

---

## 2. FILE STRUCTURE

```
/data/.openclaw/workspace-neo/ventures/builds/gpt-model-router/
├── README.md
├── docker-compose.yml
├── Dockerfile
├── .env.example
├── requirements.txt
│
├── src/
│   ├── __init__.py
│   ├── main.py                     # FastAPI application entry point
│   ├── config.py                   # Configuration management (Pydantic Settings)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── requests.py             # API request schemas (OpenAI-compatible)
│   │   ├── responses.py            # API response schemas
│   │   ├── routing.py              # Routing decision, outcome models
│   │   └── analytics.py            # Analytics data models
│   │
│   ├── classifier/
│   │   ├── __init__.py
│   │   ├── embedding.py            # sentence-transformers wrapper
│   │   ├── features.py             # Feature extraction from requests
│   │   ├── predictor.py            # Logistic regression classifier
│   │   └── training.py             # Model training/update pipeline
│   │
│   ├── router/
│   │   ├── __init__.py
│   │   ├── gateway.py              # Main routing orchestrator
│   │   ├── bandit.py               # Contextual bandit implementation
│   │   ├── selector.py             # Provider selection logic
│   │   └── cache.py                # Redis caching layer
│   │
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py                 # Abstract provider interface
│   │   ├── openai_provider.py      # GPT-5.4 Standard/Thinking/Pro
│   │   ├── deepseek_provider.py    # DeepSeek V4 integration
│   │   ├── anthropic_provider.py   # Claude integration
│   │   └── factory.py              # Provider factory
│   │
│   ├── budget/
│   │   ├── __init__.py
│   │   ├── monitor.py              # Real-time spend tracking
│   │   ├── alerts.py               # Alert generation and dispatch
│   │   └── limits.py               # Budget limit enforcement
│   │
│   ├── analytics/
│   │   ├── __init__.py
│   │   ├── aggregator.py           # Metrics aggregation
│   │   ├── reporter.py             # Report generation
│   │   └── audit.py                # Decision audit trail
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging.py              # Structured logging
│       └── metrics.py              # Prometheus metrics
│
├── dashboard/
│   ├── package.json
│   ├── next.config.js
│   ├── tailwind.config.js
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.tsx
│   │   │   ├── page.tsx            # Main dashboard
│   │   │   ├── decisions/
│   │   │   │   └── page.tsx        # Routing decisions view
│   │   │   ├── savings/
│   │   │   │   └── page.tsx        # Cost savings reports
│   │   │   └── settings/
│   │   │       └── page.tsx        # Budget/settings management
│   │   ├── components/
│   │   │   ├── DecisionTable.tsx
│   │   │   ├── SavingsChart.tsx
│   │   │   ├── BudgetCard.tsx
│   │   │   └── AlertConfig.tsx
│   │   └── lib/
│   │       └── api.ts              # API client
│   └── public/
│
├── ml/
│   ├── training/
│   │   ├── train_classifier.py     # Training script for classifier
│   │   └── train_bandit.py         # Bandit warm-start training
│   └── models/                     # Saved model artifacts
│       ├── classifier_v1.pkl
│       └── bandit_weights_v1.json
│
├── migrations/
│   ├── 001_initial_schema.sql      # PostgreSQL schema
│   └── 002_analytics_indexes.sql   # Performance indexes
│
└── tests/
    ├── conftest.py
    ├── test_classifier.py
    ├── test_router.py
    ├── test_providers.py
    ├── test_budget.py
    └── test_integration.py
```

---

## 3. MVP FEATURES (5 Total)

### Feature 1: Automatic Task Classifier

**Purpose:** Analyze incoming queries and predict the optimal model variant with confidence scores.

**Implementation:**
- Lightweight sentence-transformer (`all-MiniLM-L6-v2`) for embeddings
- Logistic regression classifier (interpretable, fast)
- Features: embedding vector + request metadata (token estimate, presence of code blocks, question marks, etc.)
- Output: Complexity class (simple/moderate/complex) + confidence score

**Acceptance Criteria:**
1. Classifier latency < 50ms for 95th percentile of requests
2. Classification accuracy ≥ 85% on held-out test set (validated against human-labeled ground truth)
3. Confidence scores are calibrated (80% confidence means 80% actual accuracy)
4. Logs every decision with: timestamp, request hash, predicted class, confidence, rationale
5. Supports graceful degradation: if classifier fails, defaults to mid-tier model

**Test Criteria:**
- Unit test: classifier returns valid complexity class for sample inputs
- Unit test: confidence scores are in [0, 1] range
- Integration test: full request pipeline includes classification step
- Load test: 1000 classifications complete in < 10 seconds
- Accuracy test: evaluate on 500 labeled examples, verify ≥ 85% accuracy

---

### Feature 2: Cost-Performance Learning Loop

**Purpose:** Continuously learn from routing outcomes to maximize quality-per-dollar.

**Implementation:**
- Contextual bandit algorithm (LinUCB) for exploration/exploitation balance
- Context features: embedding of task + time of day + historical provider performance
- Reward signal: quality_score / actual_cost (normalized)
- Online learning: update after each outcome
- Configurable preference: cost_first (maximize savings) or quality_first (maximize performance)

**Acceptance Criteria:**
1. Bandit converges to stable provider preferences within 1000 requests (empirically verified)
2. Exploration rate configurable (default: 10% exploration, 90% exploitation)
3. Learning persists across restarts (save/load weights)
4. Supports "warm start" from historical data
5. Provides epsilon-greedy fallback for cold-start scenarios
6. Measurable improvement: demonstrate 15% cost reduction vs random routing after 500 requests on synthetic benchmark

**Test Criteria:**
- Unit test: bandit updates weights correctly after reward feedback
- Unit test: bandit selects from available providers only
- Integration test: outcome logged correctly triggers bandit update
- Simulation test: run 1000 synthetic requests, verify convergence pattern
- A/B test: compare learned routing vs baseline on held-out task set

---

### Feature 3: Multi-Provider Fallback Router

**Purpose:** Route to DeepSeek V4 or Anthropic Claude when they offer better cost-quality tradeoffs.

**Implementation:**
- Unified provider interface (`BaseProvider`)
- Provider implementations for OpenAI, DeepSeek, Anthropic
- Response normalization layer (convert provider-specific formats to OpenAI-compatible)
- Fallback chain: primary selection → on failure, try next best option → log failover
- Cost mapping: maintain current pricing table (configurable)

**Acceptance Criteria:**
1. Supports at minimum: GPT-5.4 (Standard/Thinking/Pro), DeepSeek V4 (chat/reasoner), Claude (Sonnet/Opus)
2. Response time from fallback provider < 200% of primary provider
3. Response format is OpenAI-compatible (client sees no difference)
4. Failover triggers automatically on: HTTP 5xx, timeout (>30s), rate limit (429 with retry-after > 60s)
5. Logs all provider switches with reason and latency delta
6. Provider credentials configurable via environment variables

**Test Criteria:**
- Unit test: each provider returns OpenAI-compatible format
- Unit test: failover triggers on simulated provider failure
- Unit test: response normalization handles edge cases (empty content, tool calls, streaming)
- Integration test: actual API calls to each provider (mock in CI)
- Load test: 100 concurrent requests distributed across providers

---

### Feature 4: Real-Time Budget Monitor & Alerts

**Purpose:** Track spend velocity and alert when budgets are exceeded.

**Implementation:**
- Redis counter for real-time spend tracking (projected monthly spend)
- Time-windowed aggregation (sliding window for velocity)
- Alert channels: webhook, email (via SendGrid), Slack
- Budget scopes: global, per-project, per-feature, per-team
- Projection: linear extrapolation from current burn rate

**Acceptance Criteria:**
1. Budget tracking latency < 5 seconds from request completion
2. Supports daily, weekly, monthly budget limits
3. Alert triggers at: 50%, 75%, 90%, 100% of budget
4. Velocity alert: triggers if projected monthly spend > 120% of monthly budget
5. Alert payload includes: current spend, budget limit, percentage, top spending features, recommendations
6. Budget enforcement mode: warn (default) or block (optional, returns 429)

**Test Criteria:**
- Unit test: budget accumulator correctly sums costs
- Unit test: alerts fire at correct thresholds
- Integration test: budget state persists across API calls
- Load test: 10,000 requests processed, budget counters accurate
- Alert test: verify webhook payload format and delivery

---

### Feature 5: Transparent Analytics Dashboard

**Purpose:** Web UI showing routing decisions, costs, savings, and quality metrics.

**Implementation:**
- Next.js frontend with Tailwind CSS
- API endpoints for aggregated metrics
- Real-time WebSocket updates for live decision feed (optional, polling fallback)
- Export to CSV/JSON for finance teams
- Role-based access (viewer, admin)

**Acceptance Criteria:**
1. Dashboard loads in < 3 seconds
2. Shows: total requests, total cost, savings vs baseline, routing distribution by provider
3. Decision log: filterable by time range, provider, confidence level, project
4. Savings calculation: compare actual cost vs "always use most expensive model" baseline
5. Quality metrics: track success rate, average latency, error rate per provider
6. Export function generates CSV with: timestamp, provider, model, cost, confidence, outcome score
7. Mobile-responsive layout

**Test Criteria:**
- E2E test: dashboard loads and displays data
- E2E test: filtering decisions by date range works
- E2E test: export generates valid CSV
- API test: all dashboard endpoints return valid JSON
- Accessibility test: passes basic a11y checks (contrast, labels)

---

## 4. BUILD SEQUENCE

### Phase 1: Foundation (Week 1)

**Step 1.1: Project Skeleton & Dependencies**
- Create directory structure
- Initialize Python project with Poetry/pip requirements
- Set up FastAPI application skeleton
- Configure Docker and docker-compose
- Create `.env.example` with all required variables

**Step 1.2: Database Schema**
- Create PostgreSQL schema (migrations/001_initial_schema.sql)
- Tables: routing_decisions, provider_outcomes, budget_snapshots, alert_history
- Set up SQLAlchemy models
- Create database connection pool

**Step 1.3: Provider Interface & OpenAI Integration**
- Define `BaseProvider` abstract class
- Implement `OpenAIProvider` with GPT-5.4 variants
- Add request/response models (OpenAI-compatible)
- Create provider factory

**Deliverable:** API server starts, can proxy requests to OpenAI

---

### Phase 2: Core Intelligence (Week 2)

**Step 2.1: Task Classifier**
- Integrate sentence-transformers (`all-MiniLM-L6-v2`)
- Build feature extraction pipeline
- Train initial logistic regression model (use synthetic data if needed)
- Add classification endpoint
- Log all classifications

**Step 2.2: Contextual Bandit Implementation**
- Implement LinUCB algorithm
- Create context feature builder (embedding + metadata)
- Build reward calculation (quality/cost ratio)
- Add bandit model persistence (save/load)

**Step 2.3: Routing Gateway**
- Integrate classifier → bandit → provider selection
- Build request/response pipeline
- Add decision logging to database
- Create outcome feedback endpoint (for quality scores)

**Deliverable:** Requests are classified and routed, decisions logged

---

### Phase 3: Multi-Provider & Optimization (Week 3)

**Step 3.1: DeepSeek V4 Integration**
- Implement `DeepSeekProvider`
- Add response normalization
- Test cost-quality comparison

**Step 3.2: Anthropic Claude Integration**
- Implement `AnthropicProvider`
- Normalize Claude responses to OpenAI format
- Handle streaming responses

**Step 3.3: Fallback & Retry Logic**
- Build failover chain
- Add circuit breaker pattern
- Implement retry with exponential backoff
- Log all failover events

**Step 3.4: Bandit Training Pipeline**
- Create training script for warm-start
- Generate synthetic historical data
- Validate convergence on test scenarios

**Deliverable:** Multi-provider routing with fallback, bandit learning

---

### Phase 4: Budget & Monitoring (Week 4)

**Step 4.1: Budget Tracking**
- Implement Redis-based spend counters
- Create budget configuration API
- Add spend projection logic
- Build budget query endpoints

**Step 4.2: Alert System**
- Design alert rule engine
- Implement webhook dispatcher
- Add email notification (SendGrid integration)
- Create alert history logging

**Step 4.3: Prometheus Metrics**
- Add counters: requests_total, routing_decisions_total, provider_errors_total
- Add histograms: request_latency_seconds, cost_dollars
- Add gauges: budget_remaining_ratio, bandit_exploration_rate
- Create Grafana dashboard JSON

**Deliverable:** Budget monitoring, alerts, metrics export

---

### Phase 5: Analytics Dashboard (Week 5)

**Step 5.1: Dashboard Frontend Setup**
- Initialize Next.js project in `/dashboard`
- Configure Tailwind CSS
- Set up API client with SWR for data fetching
- Create layout and navigation

**Step 5.2: Dashboard Pages**
- Build main dashboard (overview cards, charts)
- Build decisions page (table with filters)
- Build savings page (cost analysis, baseline comparison)
- Build settings page (budget config, alert config)

**Step 5.3: Backend API for Dashboard**
- Create analytics aggregation endpoints
- Build decision query API with filters
- Implement CSV export
- Add WebSocket endpoint for real-time updates (optional)

**Deliverable:** Functional web dashboard

---

### Phase 6: Integration & Pilot Prep (Week 6)

**Step 6.1: End-to-End Testing**
- Write integration tests covering full flow
- Test with real provider APIs (rate-limited)
- Validate savings calculations
- Performance testing (100 concurrent requests)

**Step 6.2: Documentation**
- API documentation (OpenAPI spec)
- Integration guide for clients
- Deployment guide (self-hosted vs cloud)
- Pricing/savings calculation methodology

**Step 6.3: Pilot Customer Onboarding Prep**
- Create pilot signup flow
- Build baseline measurement tool (analyzes existing API usage)
- Design savings report template
- Set up monitoring for pilot customers

**Deliverable:** Production-ready MVP, pilot-ready

---

## 5. API SPECIFICATION (MVP)

### Main Router Endpoint
```
POST /v1/chat/completions
Authorization: Bearer {router_api_key}
Content-Type: application/json

{
  "model": "router-auto",  // or specific: "gpt-5.4-standard", "deepseek-v4"
  "messages": [...],
  "temperature": 0.7,
  // All standard OpenAI parameters supported
}
```

Response: OpenAI-compatible format with additional headers:
- `X-Router-Provider`: Selected provider
- `X-Router-Model`: Actual model used
- `X-Router-Confidence`: Classification confidence
- `X-Router-Cost`: Actual cost in USD

### Configuration Endpoints
```
GET    /v1/admin/budget                    # Get current budget status
PUT    /v1/admin/budget                    # Update budget limits
GET    /v1/admin/decisions                 # Query routing decisions
GET    /v1/admin/analytics/savings         # Get savings report
GET    /v1/admin/analytics/providers       # Provider performance
POST   /v1/admin/feedback                  # Submit outcome quality score
```

---

## 6. CONFIGURATION

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `ROUTER_API_KEY` | Master API key for router | (required) |
| `DATABASE_URL` | PostgreSQL connection string | (required) |
| `REDIS_URL` | Redis connection string | `redis://localhost:6379` |
| `OPENAI_API_KEY` | OpenAI API key | (required) |
| `DEEPSEEK_API_KEY` | DeepSeek API key | (optional) |
| `ANTHROPIC_API_KEY` | Anthropic API key | (optional) |
| `CLASSIFIER_MODEL` | Embedding model name | `all-MiniLM-L6-v2` |
| `BANDIT_EXPLORATION` | Epsilon for bandit | `0.1` |
| `DEFAULT_PREFERENCE` | `cost` or `quality` | `cost` |
| `ALERT_WEBHOOK_URL` | Webhook for alerts | (optional) |
| `SENDGRID_API_KEY` | For email alerts | (optional) |

---

## 7. ACCEPTANCE CRITERIA (Overall MVP)

1. **Router can proxy** requests to GPT-5.4, DeepSeek V4, and Claude with zero client code changes
2. **Classifier achieves** ≥ 85% accuracy on validation set
3. **Bandit demonstrates** 15% cost savings vs random routing after 500 requests
4. **Budget alerts fire** within 5 seconds of threshold breach
5. **Dashboard displays** real-time routing decisions and savings metrics
6. **Failover completes** in < 2x primary provider latency
7. **All decisions logged** with full audit trail (rationale, confidence, outcome)
8. **API response time** p95 < 500ms (including classification overhead)

---

## 8. RISKS & MITIGATIONS

| Risk | Mitigation |
|------|------------|
| Bandit converges slowly | Warm-start from synthetic data; offer manual override |
| Provider API changes | Abstract provider interface; versioned clients |
| Classification inaccuracy | Confidence threshold for manual review; fallback to safe default |
| Budget miscalculation | Conservative estimates; daily reconciliation with actual invoices |
| Customer data privacy | No prompt logging (only embeddings); BYOK deployment option |

---

## 9. SUCCESS METRICS (Pilot Phase)

| Metric | Target |
|--------|--------|
| Pilot customers onboarded | 3 |
| Verified cost savings | ≥ 20% vs baseline |
| Router uptime | ≥ 99.5% |
| Customer satisfaction | ≥ 8/10 NPS |
| Conversion to paid | ≥ 2 of 3 pilots |

---

**Blueprint Status:** COMPLETE  
**Next Step:** CODER reads this BLUEPRINT.md, starts at Phase 1, Step 1.1
