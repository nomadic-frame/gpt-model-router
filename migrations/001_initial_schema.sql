-- Initial database schema for GPT Model Router

CREATE TABLE IF NOT EXISTS routing_decisions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    request_hash VARCHAR(64) NOT NULL,
    predicted_complexity VARCHAR(20) NOT NULL,
    confidence FLOAT NOT NULL,
    selected_provider VARCHAR(50) NOT NULL,
    selected_model VARCHAR(100) NOT NULL,
    rationale TEXT,
    context_features JSONB
);

CREATE TABLE IF NOT EXISTS provider_outcomes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    decision_id UUID REFERENCES routing_decisions(id),
    provider VARCHAR(50) NOT NULL,
    model VARCHAR(100) NOT NULL,
    actual_cost FLOAT NOT NULL,
    latency_ms INTEGER NOT NULL,
    success BOOLEAN NOT NULL,
    quality_score FLOAT,
    error_message TEXT,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS budget_snapshots (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id VARCHAR(100) NOT NULL,
    daily_spend FLOAT DEFAULT 0,
    weekly_spend FLOAT DEFAULT 0,
    monthly_spend FLOAT DEFAULT 0,
    projected_monthly FLOAT DEFAULT 0,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS alert_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    alert_type VARCHAR(50) NOT NULL,
    severity VARCHAR(20) NOT NULL,
    message TEXT NOT NULL,
    budget_scope VARCHAR(50),
    current_spend FLOAT,
    budget_limit FLOAT,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Indexes for performance
CREATE INDEX idx_decisions_timestamp ON routing_decisions(timestamp);
CREATE INDEX idx_decisions_hash ON routing_decisions(request_hash);
CREATE INDEX idx_outcomes_decision ON provider_outcomes(decision_id);
CREATE INDEX idx_outcomes_timestamp ON provider_outcomes(timestamp);
