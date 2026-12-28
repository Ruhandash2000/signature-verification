-- Allow NULL similarity_percent and euclidean_distance when no signature is found.
ALTER TABLE public.verifications
  ALTER COLUMN similarity_percent DROP NOT NULL,
  ALTER COLUMN euclidean_distance DROP NOT NULL;
