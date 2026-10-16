-- Diseño referencial para la fase futura. La v0.1 usa SQLite local.
-- No ejecutar este archivo todavía: antes se necesitan políticas RLS y autenticación.
CREATE TABLE IF NOT EXISTS paper_simulations (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  owner_id uuid NOT NULL REFERENCES auth.users(id),
  initial_balance numeric(16,6) NOT NULL DEFAULT 15,
  simulated_date date,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS paper_trades (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  simulation_id uuid NOT NULL REFERENCES paper_simulations(id),
  simulated_date date NOT NULL,
  symbol text NOT NULL,
  side text NOT NULL CHECK (side IN ('BUY','SELL')),
  quantity numeric(18,8) NOT NULL CHECK (quantity > 0),
  price numeric(18,8) NOT NULL CHECK (price > 0),
  fee numeric(18,8) NOT NULL DEFAULT 0,
  reason text NOT NULL
);
-- RLS requerido antes de desplegar con usuarios.
ALTER TABLE paper_simulations ENABLE ROW LEVEL SECURITY;
ALTER TABLE paper_trades ENABLE ROW LEVEL SECURITY;
