# conversation-simulator
A system to simulate interpersonal conversation on a specific topic using LLMs

## Design Concept
- The user uses a configuration file to specify the topic of the conversation, the desired length of the conversation, and the personality descriptions of the participants and the moderator. 
- The conversation flow:
    1. The conversation starts with the moderator introducing the topic to all participants, and then
    2. the participants start to take turns to express their opinions based on their personality settings.
    3. After the first round of discussion, the participants can speak out of turn. They can even interrupt other participants based on the personality settings.
    4. When reaching the desired length (in turns, number of words, or equivalent time span), the moderator asks participants to conclude their discussion.
- The simulation of the conversation can be accomplished with multiple calls to LLMs.

## Working Implementation
- A working implementation of "forum discussion simulator" is located in `app` directory.


