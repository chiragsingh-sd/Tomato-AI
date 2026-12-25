-- M8: Idempotent TOM- demo orders and mock_escalations table (preserves existing ORD-* rows).

CREATE TABLE IF NOT EXISTS mock_escalations (
    id         BIGSERIAL PRIMARY KEY,
    order_id   TEXT NOT NULL UNIQUE REFERENCES mock_orders(order_id) ON DELETE CASCADE,
    reason     TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'open',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO mock_orders (order_id, customer_name, item_name, amount_inr, status, purchased_at, notes)
VALUES
    ('TOM-1001', 'Ananya Rao', 'Bluetooth Speaker', 1200.00, 'delivered', NOW() - INTERVAL '5 days', 'Damaged packaging on arrival'),
    ('TOM-1002', 'Karan Mehta', 'Desk Lamp', 850.00, 'delivered', NOW() - INTERVAL '45 days', 'Outside 30-day return window'),
    ('TOM-1003', 'Meera Joshi', 'HDMI Adapter', 600.00, 'refunded', NOW() - INTERVAL '10 days', 'Already refunded earlier'),
    ('TOM-1004', 'Siddharth Verma', 'Studio Monitor Headphones', 8500.00, 'delivered', NOW() - INTERVAL '3 days', 'High-value order exceeding 5000 INR auto-refund cap'),
    ('TOM-1005', 'Diya Nair', 'Travel Mug', 950.00, 'delivered', NOW() - INTERVAL '4 days', 'Contact demo.buyer@example.com or 9876543210')
ON CONFLICT (order_id) DO NOTHING;

INSERT INTO mock_refunds (order_id, amount_inr, reason, status)
VALUES ('TOM-1003', 600.00, 'Seeded prior refund', 'issued')
ON CONFLICT (order_id) DO NOTHING;
