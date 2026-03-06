import argparse
import yaml
import sys
import os
import logging
from typing import Dict, Any

# Adjust path to find local modules if running from root
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.engine import SimulationEngine

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def load_config(config_path: str) -> Dict[str, Any]:
    """Parses the YAML configuration file."""
    if not os.path.exists(config_path):
        logger.error(f"Configuration file not found: {config_path}")
        sys.exit(1)
        
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="LLM Conversation Simulation Engine")
    
    parser.add_argument(
        "--config", 
        type=str, 
        required=True, 
        help="Path to the simulation configuration YAML file."
    )
    
    parser.add_argument(
        "--output", 
        type=str, 
        default="./logs", 
        help="Directory to save the conversation logs."
    )

    args = parser.parse_args()

    # 1. Load Configuration
    logger.info(f"Loading configuration from {args.config}...")
    config = load_config(args.config)

    # 2. Validate Output Directory
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        logger.info(f"Created output directory: {args.output}")

    # 3. Initialize Engine
    logger.info("Initializing Simulation Engine...")
    try:
        engine = SimulationEngine(config)
    except Exception as e:
        logger.critical(f"Failed to initialize engine: {e}")
        sys.exit(1)

    # 4. Run Simulation Loop
    logger.info(f"Starting simulation on topic: '{config['conversation']['topic']}'")
    
    try:
        engine.run()
    except KeyboardInterrupt:
        logger.warning("\nSimulation interrupted by user.")
        # Attempt to save partial progress
        engine.memory.save_to_disk(
            os.path.join(args.output, f"interrupted_{int(time.time())}.json"), 
            config['conversation']['topic']
        )
        sys.exit(0)
    except Exception as e:
        logger.error(f"Runtime error during simulation: {e}", exc_info=True)
        sys.exit(1)

    # 5. Save Final Artifacts
    output_file = os.path.join(
        args.output, 
        f"conversation_{int(time.strftime("%Y%m%d_%H%M%S", time.gmtime()))}.json"
    )
    engine.memory.save_to_disk(output_file, config['conversation']['topic'])
    engine.memory.save_markdown(output_file.replace('.json', '.md'), config['conversation']['topic'])
    logger.info(f"Simulation finished successfully. Log saved to {output_file}")

if __name__ == "__main__":
    import time # Needed for timestamping inside main
    main()