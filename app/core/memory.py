import json
import time
import tiktoken
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field

# --- Data Models ---

class Message(BaseModel):
    """Represents a single atomic dialogue turn."""
    id: int
    timestamp: float
    role: str          # "system", "user", or specific agent name like "Moderator"
    sender_name: str   # The display name of the agent
    content: str
    is_summary: bool = False

class HistorySnapshot(BaseModel):
    """Used for version control of the conversation."""
    timestamp: float
    summary_state: str
    buffer_state: List[Dict[str, Any]]

# --- Memory Store Class ---

class MemoryStore:
    def __init__(self, 
                 tokenizer_model: str = "gemini-2.5-flash", 
                 max_context_tokens: int = 4000, 
                 summary_threshold: int = 3000):
        """
        Args:
            tokenizer_model: The model name for tiktoken (e.g., 'gpt-4', 'gpt-3.5-turbo').
            max_context_tokens: The safety limit for the context window sent to LLM.
            summary_threshold: Token count that triggers a summarization event.
        """
        # 1. Full Audit Log (Never deleted, used for final transcript)
        self.full_history: List[Message] = []  
        
        # 2. Active Context (Mutable)
        self.buffer: List[Message] = []        # Recent messages (Short-term memory)
        self.running_summary: str = ""         # Compressed past (Long-term memory)
        
        # 3. Settings
        self.max_context_tokens = max_context_tokens
        self.summary_threshold = summary_threshold
        
        # 4. Tokenizer Setup
        try:
            self.encoder = tiktoken.encoding_for_model(tokenizer_model)
        except KeyError:
            # Fallback for generic usage
            self.encoder = tiktoken.get_encoding("cl100k_base")

        self._message_counter = 0
        self.snapshots: List[HistorySnapshot] = []

    def _count_tokens(self, text: str) -> int:
        """Accurate token counting using tiktoken."""
        return len(self.encoder.encode(text))

    def add_message(self, sender: str, content: str, role: str = "user") -> Message:
        """
        Adds a message to both the permanent history and the active buffer.
        Returns the created Message object.
        """
        msg = Message(
            id=self._message_counter,
            timestamp=time.time(),
            role=role,
            sender_name=sender,
            content=content
        )
        self._message_counter += 1

        self.full_history.append(msg)
        self.buffer.append(msg)
        return msg

    def get_current_context_token_count(self) -> int:
        """
        Calculates tokens for the current 'view' (Summary + Buffer).
        Adds a small overhead buffer for message formatting.
        """
        summary_tokens = self._count_tokens(self.running_summary)
        # Estimate: content tokens + 4 tokens overhead per message for formatting
        buffer_tokens = sum(self._count_tokens(m.content) + 4 for m in self.buffer) 
        return summary_tokens + buffer_tokens

    def needs_summarization(self) -> bool:
        """Checks if the active context size exceeds the configured threshold."""
        return self.get_current_context_token_count() > self.summary_threshold

    def get_messages_to_summarize(self, keep_recent: int = 5) -> str:
        """
        Selects older messages from the buffer to be compacted.
        Crucially, it LEAVES the most recent 'keep_recent' messages alone
        so agents don't lose immediate context.
        
        Returns: A single string of text to send to the Summarizer LLM.
        """
        if len(self.buffer) <= keep_recent:
            return ""
        
        # Slice the messages that are dropping off the buffer
        to_summarize = self.buffer[:-keep_recent]
        
        # Format them for the LLM to read
        text_block = "\n".join([f"{m.sender_name}: {m.content}" for m in to_summarize])
        return text_block

    def apply_summary(self, new_summary_segment: str, keep_recent: int = 5):
        """
        Updates the running summary and physically removes old messages from the buffer.
        
        Args:
            new_summary_segment: The output from the Summarizer LLM.
            keep_recent: Must match the value used in get_messages_to_summarize.
        """
        timestamp = time.strftime("%H:%M:%S", time.localtime())
        
        # Append new summary data to the running narrative
        if self.running_summary:
            self.running_summary += f"\n[Update {timestamp}]: {new_summary_segment}"
        else:
            self.running_summary = f"[Conversation Start]: {new_summary_segment}"

        # Prune the buffer
        if len(self.buffer) > keep_recent:
            self.buffer = self.buffer[-keep_recent:]
            
        print(f"DEBUG: Memory compacted. Buffer reduced to last {len(self.buffer)} messages.")

    def get_context_for_llm(self) -> str:
        """
        Constructs the final prompt string to send to the Agent LLMs.
        Structure: [Long-term Summary] + [Separator] + [Short-term Buffer]
        """
        context_parts = []
        
        # 1. Long Term Memory
        if self.running_summary:
            context_parts.append(f"--- PREVIOUS CONVERSATION SUMMARY ---\n{self.running_summary}\n")
        
        # 2. Short Term Memory
        context_parts.append("--- CURRENT TRANSCRIPT ---")
        for msg in self.buffer:
            context_parts.append(f"{msg.sender_name}: {msg.content}")
            
        return "\n".join(context_parts)

    def create_snapshot(self):
        """
        Saves the current state (Requirement #4).
        Useful if you want to branch the conversation or retry a turn.
        """
        snapshot = HistorySnapshot(
            timestamp=time.time(),
            summary_state=self.running_summary,
            buffer_state=[m.dict() for m in self.buffer]
        )
        self.snapshots.append(snapshot)
        return len(self.snapshots) - 1

    def restore_snapshot(self, snapshot_index: int):
        """Restores memory to a previous state."""
        if 0 <= snapshot_index < len(self.snapshots):
            snap = self.snapshots[snapshot_index]
            self.running_summary = snap.summary_state
            # Reconstruct Message objects from dicts
            self.buffer = [Message(**m) for m in snap.buffer_state]
            # Note: We do NOT revert full_history, as that is the audit log.

    def save_to_disk(self, filepath: str, topic: str):
        """Exports the full history to JSON."""
        data = {
            "meta": {"topic": topic, "timestamp": time.time()},
            "final_summary": self.running_summary,
            "full_transcript": [m.dict() for m in self.full_history],
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)

    def save_markdown(self, filepath: str, topic: str):
        """Exports the full history to Markdown."""
        import pandas as pd
        full_transcript = [m.dict() for m in self.full_history]
        conv = pd.DataFrame(full_transcript).loc[:,['sender_name','content']]
        # Compose the markdown
        md = ''
        md+='# Topic\n\n'
        md+=topic
        md+='\n\n\n\n## Transcript\n\n'
        for idx, row in conv.iterrows():
            md+='**'+row['sender_name']+'**: '
            md+=row['content']
            md+='\n\n\n'
        # Word count
        wc_list = [len(sentence) for sentence in conv['content']]
        wc = sum(wc_list)
        md+='\n\n\n\n### Word Counts: '+ str(wc) +'\n\n'
        # Write to file
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(md)
