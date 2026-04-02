-- Performance indexes for analytics queries

CREATE INDEX idx_decisions_provider ON routing_decisions(selected_provider);
CREATE INDEX idx_decisions_complexity ON routing_decisions(predicted_complexity);
CREATE INDEX idx_outcomes_success ON provider_outcomes(success);
CREATE INDEX idx_outcomes_provider ON provider_outcomes(provider);
CREATE INDEX idx_budget_project ON budget_snapshots(project_id);
CREATE INDEX idx_alerts_type ON alert_history(alert_type);
CREATE INDEX idx_alerts_timestamp ON alert_history(timestamp);
