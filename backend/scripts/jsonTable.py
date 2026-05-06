import json
import os
import psycopg2
from psycopg2.extras import execute_values, Json
import requests  # Changed import to psycopg2.extras
from backend.videoframe.frameExtraction import vectormodel


# 1. Database connection details
DB_CONFIG = {
    "host": "localhost",
    "database": "mydatabase",
    "user": "myuser",
    "password": "mypassword",
    "port": "5432"
}
DB_URL = "postgresql+psycopg://myuser:mypassword@localhost:5432/mydatabase"

def upload_json_to_db(json_file_path):
    # Step 1: Check File Existence
    if os.path.exists(json_file_path):
        print(f"STEP 1: Found file at {json_file_path}")
    else:
        print(f"STEP 1 ERROR: File '{json_file_path}' not found in {os.getcwd()}")
        return

    conn = None
    try:
        # Step 2: Load and Parse JSON
        with open(json_file_path, 'r') as f:
            data = json.load(f)
            print(f"STEP 2: JSON parsed successfully. {len(data)} items detected.")

        # Step 3: Connect to Database
        print(f"--- Attempting connection to {DB_CONFIG['host']}...")
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        print(f"STEP 3: Database connection established.")
        # STEP 3.1: Enable pgvector extension
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        
        # STEP 3.2: Create table with CORRECT dimension (384 for MiniLM)
        create_table_query = """
        CREATE TABLE IF NOT EXISTS video_manifest (
            frame_idx INTEGER,
            timestamp_sec FLOAT,
            file_path TEXT,
            transcript TEXT,
            objects JSONB,
            description TEXT,
            embedding VECTOR(768)  
        );
        """
        cur.execute(create_table_query)
        conn.commit()
        print("Table 'video_manifest' created or already exists.")

        # Step 4: Prepare Data Mapping
        # Use json.dumps for the objects column to ensure it's a valid string for JSONB
        values = []
        for item in data:
            values.append((
                item.get('frame_idx'),
                item.get('timestamp_sec'),
                item.get('file_path'),
                item.get('transcript'),
                json.dumps(item.get('objects', [])), # Use json.dumps here
                item.get('description'),
                item.get('embedding') 
            ))
        print(f"STEP 4: Data mapped to table schema.")

        # Step 4.3: trucate table before insert
        cur.execute("TRUNCATE TABLE video_manifest;")
        print("Table 'video_manifest' truncated before insert.")
        # Step 5: Execute Insert
       

        # Note: We use %s::vector to explicitly cast the list to the vector type
        query = """
            INSERT INTO video_manifest 
            (frame_idx, timestamp_sec, file_path, transcript, objects, description, embedding)
            VALUES %s
        """
        execute_values(cur, query, values)
        print(f"STEP 5: Bulk insert command sent to Postgres.")

        # Step 6: Commit
        conn.commit()
        print(f"STEP 6: Transaction committed. Successfully inserted {len(values)} records!")

    except Exception as e:
        print(f" ERROR DURING EXECUTION: {e}")
        if conn: conn.rollback() # Always rollback on error!
    finally:
        if conn:
            cur.close()
            conn.close()
            print("--- Database connection closed safely. ---")

def getVideoContext(query):
    query_vector = vectormodel.encode(query).tolist()
    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT timestamp_sec, file_path, description, objects, transcript 
                FROM video_manifest 
                ORDER BY embedding <=> %s::vector LIMIT 5
            """, (query_vector,))
            rows = cur.fetchall()
    context = ""
    for row in rows:
        context += f"\n- At {row[0]}s in {row[1]}: {row[2]}. (Detected: {row[4]})"
    return context

def ask_remote_llm(question):
    context = getVideoContext(question)
    
    prompt = f"""You are a video assistant. Use the audio to infer what is happening in the video. Use the objects and descriptions to infer the scene. Answer the question based on the following context from the video:
    {context}
    
    Question: {question}
    Answer:"""

    # Send to your Remote machine (VPN IP)
    response = requests.post(
        "http://127.0.0.1:1234/v1/chat/completions",
        json={
            "model": "unsloth/Qwen3-14B-GGUF", 
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    return response.json()['choices'][0]['message']['content']


if __name__ == "__main__":
    upload_json_to_db('video_manifest.json')