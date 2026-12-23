-- Track in-flight estimated budget reservations so parallel requests cannot
-- overspend a team's budget_inr.
ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS reserved_inr NUMERIC(14, 6) NOT NULL DEFAULT 0;
