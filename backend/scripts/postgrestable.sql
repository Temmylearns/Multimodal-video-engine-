 CREATE EXTENSION IF NOT EXISTS vector;
 CREATE TABLE IF NOT EXISTS video_manifest (
   id           BIGSERIAL PRIMARY KEY,
   frame_idx     INTEGER NOT NULL,
   timestamp_sec NUMERIC(10,2) NOT NULL,
   file_path     TEXT NOT NULL,
 transcript    TEXT,
  objects       TEXT,
  description   TEXT,
    embedding     vector(384),
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
 );