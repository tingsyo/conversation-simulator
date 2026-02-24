import sys
import os
import json
import logging
import asyncio
from typing import Dict, Any, AsyncGenerator
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure we can import core modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.engine import SimulationEngine, ConversationState

# --- Configuration ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

app = FastAPI(title="Conversation Simulation API")

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Data Models ---
# These mirror the structure of your YAML config
class SimulationConfig(BaseModel):
    conversation: Dict[str, Any]
    moderator: Dict[str, Any]
    participants: list[Dict[str, Any]]

# --- Streaming Logic ---

async def event_generator(config_data: Dict[str, Any]) -> AsyncGenerator[str, None]:
    """
    Generator that runs the simulation step-by-step and yields SSE events.
    """
    try:
        # 1. Initialize Engine
        # We wrap the synchronous engine initialization
        engine = SimulationEngine(config_data)
        
        yield f"event: start\ndata: {json.dumps({'message': 'Simulation Initialized'})}\n\n"

        # 2. Run Loop
        while engine.state != ConversationState.FINISHED:
            # Run the blocking step() in a thread to keep the server responsive
            # This is crucial because LLM calls are slow and synchronous
            step_data = await asyncio.to_thread(engine.step)
            
            if step_data:
                # Format as Server-Sent Event
                payload = json.dumps(step_data)
                yield f"event: message\ndata: {payload}\n\n"
            
            # Small delay to ensure the stream flushes and frontend can render
            await asyncio.sleep(0.1)

        # 3. Finish
        final_log = engine.memory.save_to_disk("temp_log.json", engine.topic)
        yield f"event: end\ndata: {json.dumps({'message': 'Simulation Complete'})}\n\n"

    except Exception as e:
        logger.error(f"Simulation Error: {e}")
        error_payload = json.dumps({"error": str(e)})
        yield f"event: error\ndata: {error_payload}\n\n"

# --- Endpoints ---

@app.get("/")
async def root():
    return {"status": "online", "endpoints": ["POST /simulate"]}

@app.post("/simulate")
async def start_simulation(config: SimulationConfig):
    """
    Starts a simulation based on the provided JSON config.
    Returns a text/event-stream response.
    """
    logger.info(f"Received simulation request for topic: {config.conversation.get('topic')}")
    
    # Convert Pydantic model back to dict for the Engine
    config_dict = config.dict()
    
    return StreamingResponse(
        event_generator(config_dict),
        media_type="text/event-stream"
    )

if __name__ == "__main__":
    import uvicorn
    # Run with: python api/server.py
    uvicorn.run(app, host="127.0.0.1", port=9000)