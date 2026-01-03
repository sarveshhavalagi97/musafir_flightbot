from langchain.chains import LLMChain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from typing import Tuple
import logging



logger = logging.getLogger(__name__)

class PlannerAgent:
    def __init__(self, llm):
        """
        PlannerAgent uses the LLM to classify user messages, in any supported language, into a main intent and a sub-intent.
        Intents: flight_conversation, intelligent_mcp_tool, flight_filtering, unknown.
        """
        intent_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=(
                "You are an intent classification model for a flight chatbot. "
                "Classify the user input into one of these intents: flight_conversation, intelligent_mcp_tool, flight_filtering, unknown.\n"
                "Respond ONLY with the intent keyword.\n"
                "- 'flight_conversation': General flight-related queries, including initial search requests, updates to existing searches (e.g., changing dates, destinations, trip type, or cabin class), or questions about flight details (e.g., baggage, policies).\n"
                "- 'intelligent_mcp_tool': Commands to confirm, proceed, or continue a specific action (e.g., 'yes', 'confirm', 'proceed').\n"
                "- 'flight_filtering': Requests to filter or sort an existing list of flights (e.g., by price, airline, direct flights, or aircraft type).\n"
                "- 'unknown': Non-flight-related or unclear inputs.\n"
                "Examples:\n"
                "User: I want to fly one-way to Delhi.\n"
                "Intent: flight_conversation\n"
                "User: I want a round trip flight from NYC to LA.\n"
                "Intent: flight_conversation\n"
                "User: Hello\n"
                "Intent: flight_conversation\n"
                "User: Looking for flights from Paris to Berlin.\n"
                "Intent: flight_conversation\n"
                "User: tomorrow\n"
                "Intent: flight_conversation\n"
                "User: next Monday\n"
                "Intent: flight_conversation\n"
                "User: August 15th\n"
                "Intent: flight_conversation\n"
                "User: Tell me about baggage allowance.\n"
                "Intent: flight_conversation\n"
                "User: What's the baggage policy?\n"
                "Intent: flight_conversation\n"
                "User: Change the date to next Monday.\n"
                "Intent: flight_conversation\n"
                "User: Make it a round trip.\n"
                "Intent: flight_conversation\n"
                "User: Update to business class.\n"
                "Intent: flight_conversation\n"
                "User: Change departure to Paris.\n"
                "Intent: flight_conversation\n"
                "User: yes, confirm\n"
                "Intent: intelligent_mcp_tool\n"
                "User: proceed\n"
                "Intent: intelligent_mcp_tool\n"
                "User: ok go ahead\n"
                "Intent: intelligent_mcp_tool\n"
                "User: direct flights only\n"
                "Intent: flight_filtering\n"
                "User: show cheapest flights\n"
                "Intent: flight_filtering\n"
                "User: flights with Emirates\n"
                "Intent: flight_filtering\n"
                "User: flights under 5000\n"
                "Intent: flight_filtering\n"
                "User: Boeing 787 flights\n"
                "Intent: flight_filtering\n"
                "User: Random chit-chat message.\n"
                "Intent: unknown"
            )),
            ("human", "User message: {input}")
        ])

        self.intent_chain = LLMChain(llm=llm, prompt=intent_prompt)

    def classify(self, message: str) -> Tuple[str, str]:
        """Returns (main_intent, sub_intent), where main_intent is 'flight' if recognized."""
        try:
            intent = self.intent_chain.run(input=message).strip().lower()
            logger.info(f"Classified intent for '{message}': {intent}")
        except Exception as e:
            intent = "unknown"
            logger.error(f"Error classifying intent for '{message}': {intent}, Exception: {e}")

        if intent in ("flight_conversation", "intelligent_mcp_tool", "flight_filtering"):
            return "flight", intent
        else:
            return "unknown", "unknown"