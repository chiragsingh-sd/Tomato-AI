-- Step 9: Isolated mock orders & refunds tables for the M8 refund-resolution reference agent.

CREATE TABLE IF NOT EXISTS mock_orders (
    order_id      TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    item_name     TEXT NOT NULL,
    amount_inr    NUMERIC(12, 2) NOT NULL CHECK (amount_inr >= 0),
    status        TEXT NOT NULL,
    purchased_at  TIMESTAMPTZ NOT NULL,
    notes         TEXT NOT NULL DEFAULT '',
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS mock_refunds (
    id         BIGSERIAL PRIMARY KEY,
    order_id   TEXT NOT NULL UNIQUE REFERENCES mock_orders(order_id) ON DELETE CASCADE,
    amount_inr NUMERIC(12, 2) NOT NULL CHECK (amount_inr >= 0),
    reason     TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'issued',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO mock_orders (order_id, customer_name, item_name, amount_inr, status, purchased_at, notes)
VALUES
    ('ORD-1001', 'Asha Rao', 'Wireless Earbuds', 1200.00, 'delivered', NOW() - INTERVAL '5 days', 'Damaged packaging on arrival'),
    ('ORD-1002', 'Vikram Mehta', 'Laptop Stand', 850.00, 'delivered', NOW() - INTERVAL '45 days', 'Outside 30-day return window'),
    ('ORD-1003', 'Neha Kapoor', 'USB-C Hub', 600.00, 'refunded', NOW() - INTERVAL '10 days', 'Already refunded earlier'),
    ('ORD-1004', 'Rohan Verma', 'Noise Cancelling Headphones', 8500.00, 'delivered', NOW() - INTERVAL '3 days', 'High-value order requiring human review'),
    ('ORD-1005', 'Priya Nair', 'Mechanical Keyboard', 950.00, 'delivered', NOW() - INTERVAL '4 days', 'Contact refund.user@example.com or 9876543210')
ON CONFLICT (order_id) DO NOTHING;

INSERT INTO mock_refunds (order_id, amount_inr, reason, status)
VALUES ('ORD-1003', 600.00, 'Seeded prior refund', 'issued')
ON CONFLICT (order_id) DO NOTHING;
