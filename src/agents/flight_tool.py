import re
import json
import logging
import warnings
from typing import Optional
import asyncio
from datetime import datetime
from dateutil import parser
import uuid
from langchain.tools import Tool
from langchain.agents import initialize_agent, AgentType
from langchain.chains import LLMChain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage
from langchain.memory import ConversationBufferMemory
from langchain_mcp_adapters.client import MultiServerMCPClient
from services.prompt import FlightPromptManager
import google.api_core.exceptions
from typing import AsyncGenerator
import requests

# Import the new recommendation engine
from engines.recommendation import FlightRecommendation

#filtering thing
from engines.filter_eng import smart_filter_flights, compile_final_response,normalize_data

# Configure logging with both console and file handlers
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(console_formatter)

# Create file handler
log_file = 'flight_tools.log'
# log_file = '/app/logs/flight_tools.log'
file_handler = logging.FileHandler(log_file)
file_handler.setLevel(logging.INFO)
file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(file_formatter)

# Add handlers to logger
logger.handlers = []  # Clear any existing handlers
logger.addHandler(console_handler)
logger.addHandler(file_handler)

warnings.filterwarnings("ignore")

class MCPFlightTools:
    """Flight booking conversation manager with MCP integration and personalized recommendations."""
    
    def __init__(self, llm, prompt_manager: FlightPromptManager, memory: Optional[ConversationBufferMemory] = None, db_manager=None,mcp_client: Optional[MultiServerMCPClient] = None,):
        self.llm = llm
        self.prompt_manager = prompt_manager
        self.memory = memory or ConversationBufferMemory(return_messages=True)
        self.mcp_client = mcp_client
        self.mcp_tools = None
        self._initialized = False
        self.db_manager=db_manager
        self.mcp_response = None 
        
         # New class variable to store MCP response
        self.rejected_recommendations = {}
        # Initialize recommendation engine
        self.recommendation_engine = FlightRecommendation(db_manager) if db_manager else None

        # Initialize MCP client and tools asynchronously
        asyncio.create_task(self._initialize())

    async def _initialize(self):
        """Initialize MCP client and tools asynchronously."""
        try:
            await self.initialize_mcp_client()
            self._setup_tools()
            self._setup_agent()
            self._initialized = True
            logger.info("MCPFlightTools initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize MCPFlightTools: {e}", exc_info=True)
            self._initialized = False

    async def initialize_mcp_client(self):
        """Initialize MCP client connection."""
        if not self.mcp_client:
            self.mcp_client = MultiServerMCPClient({
                "FlightSearch": {
                    "url": "http://127.0.0.1:9002/mcp",
                    "transport": "streamable_http"
                }
            })

        try:
            self.mcp_tools = await self.mcp_client.get_tools()
            logger.info(f"MCP tools available: {[tool.name for tool in self.mcp_tools]}")
        except Exception as e:
            logger.error(f"Failed to get MCP tools: {e}", exc_info=True)
            self.mcp_tools = []

        extraction_prompt_template = """
        You are a flight booking entity extraction system.
        Extract all known structured flight booking details from the user's input.

        Return ONLY JSON in this format:
        {{
            "departure_city": "<City Name> (<IATA Code>)" or null,
            "destination_city": "<City Name> (<IATA Code>)" or null,
            "flight_type": "One Way" or "Round Trip" or null,
            "class": "Economy" or "Business" or "First" or null,
            "departure_date": "YYYY-MM-DD" or null,
            "return_date": "YYYY-MM-DD" or null,
            "adults": integer or null,
            "children": integer or null,
            "infants": integer or null
        }}

        Rules:
        - Map 3-letter IATA codes to canonical city names using known airport codes (e.g., BOM â†’ Mumbai (BOM)).
        - flight_type: detect phrases like "one way", "single", "round trip", "return".
        - class: detect economy, business, first.
        - Dates: Keep original format (e.g., "23rd Sep", "Sep 23", "tomorrow") - DO NOT convert to YYYY-MM-DD.
        - Passengers: detect numbers + "adult(s)", "child(ren)", "infant(s)".
        - If one city is known from conversation context, assign any other given city to the missing slot.
        - Do not guess values not specified.

        User input: {input}
        """
        self.extraction_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="You are a helpful assistant extracting flight info."),
            ("human", extraction_prompt_template)
        ])
        self.extraction_chain = LLMChain(llm=self.llm, prompt=self.extraction_prompt)

    def reset_session_recommendations(self, session_id: str):
        """Reset recommendation preferences for a session."""
        if self.recommendation_engine:
            self.recommendation_engine.clear_session_opt_out(session_id)
        if session_id in self.rejected_recommendations:
            del self.rejected_recommendations[session_id]
        logger.info(f"Reset recommendations for session {session_id}")

    async def detect_language(self, user_input: str) -> str:
        """Detect the language of user input using the LLM."""
        detection_prompt = f"""
        You are a language detection assistant. Given the user input, determine the language of the text and return its ISO 639-1 two-letter language code (e.g., 'en' for English, 'fr' for French, 'es' for Spanish, 'ar' for Arabic).

        User input: "{user_input}"

        Reply with ONLY the two-letter language code. If the language cannot be determined, return 'en'.
        Language code:
        """
        try:
            chain = LLMChain(
                prompt=ChatPromptTemplate.from_template(detection_prompt),
                llm=self.llm
            )
            result = await chain.ainvoke({"input": user_input})
            language_code = result.get("text", "en").strip().lower()
            if re.match(r"^[a-z]{2}$", language_code):
                return language_code
            logger.warning(f"Invalid language code detected: {language_code}, defaulting to 'en'")
            return "en"
        except Exception as e:
            logger.error(f"Language detection failed: {e}", exc_info=True)
            return "en"

    async def translate_confirmation_message(self, language: str) -> str:
        """Translate the confirmation message to the detected language."""
        if language == "en":
            return "Please type 'yes', 'confirm', or 'proceed' if you're satisfied with the above details. If not, you can update the information provided."
        
        translation_prompt = f"""
        You are a translation assistant. Translate the following English sentence into the specified language ({language}) using its ISO 639-1 code:

        English sentence: "Please type 'yes', 'confirm', or 'proceed' if you're satisfied with the above details. If not, you can update the information provided."

        Reply with ONLY the translated sentence in the specified language.
        """
        try:
            chain = LLMChain(
                prompt=ChatPromptTemplate.from_template(translation_prompt),
                llm=self.llm
            )
            result = await chain.ainvoke({"input": ""})
            return result.get("text", "").strip()
        except Exception as e:
            logger.error(f"Translation failed for language {language}: {e}", exc_info=True)
            return "Please type 'yes', 'confirm', or 'proceed' if you're satisfied with the above details. If not, you can update the information provided."

    async def translate_response(self, response: str, language: str) -> str:
        """Translate a response to the detected language if not already in it."""
        if language == "en":
            return response
        
        translation_prompt = f"""
        You are a translation assistant. Translate the following English response into the specified language ({language}) using its ISO 639-1 code, ensuring natural and fluent phrasing:

        English response: "{response}"

        Reply with ONLY the translated response in the specified language.
        """
        try:
            chain = LLMChain(
                prompt=ChatPromptTemplate.from_template(translation_prompt),
                llm=self.llm
            )
            result = await chain.ainvoke({"input": ""})
            return result.get("text", response).strip()
        except Exception as e:
            logger.error(f"Response translation failed for language {language}: {e}", exc_info=True)
            return response

    def _setup_tools(self):
        """Initialize tools for the flight assistant with agent-driven MCP tool selection."""
        async def flight_conversation_wrapper(x):
            return await self.handle_flight_conversation_internal(x)
        
        self.flight_conversation_tool = Tool(
            name="FlightConversation",
            func=flight_conversation_wrapper,
            description="Handles all flight-related conversations, including greetings, one-way, round-trip, baggage queries, and date updates. MUST ask for trip type and travel class explicitly."
        )

        self.intelligent_mcp_tool = Tool(
            name="IntelligentFlightSearch",
            func=self.call_mcp_tool_intelligently,
            description="""
            Intelligently selects and calls the appropriate MCP flight search tool based on flight payload parameters.
            This tool analyzes the payload structure and automatically determines whether to use:
            - FlightSearch for general flight searches
            - HotelSearch for hotel searches
            - FlightBooking for booking flights
            The agent should use this tool when the user confirms their flight details and a payload is ready.
            Returns structured JSON response with flight data.
            """
        )
        async def flight_filtering_wrapper(x):
            return await self.handle_flight_filtering(x if isinstance(x, str) else x.get("input", ""))

        self.flight_filtering_tool = Tool(
            name="FlightFiltering",
            func=flight_filtering_wrapper,
            description="Applies filters to previously searched flights stored in memory based on user criteria (e.g., direct flights, price, airline). Uses the flight filter engine to process requests."
        )

    

    async def handle_flight_filtering(self, user_input: str, language: str = "en", memory: Optional[ConversationBufferMemory] = None) -> dict:
        try:
            if self.mcp_response is None:
                response = "Please perform a flight search first before applying filters."
                translated = await self.translate_response(response, language)
                return {"tool": "flight_filter", "agent": "flight", "response": translated}

            # Normalize the existing mcp_response here before validation and filtering
            normalized_response = normalize_data(self.mcp_response)  # <-- Add normalization here

            # Use normalized_response for validation instead of self.mcp_response
            if "Response" not in normalized_response or "Flights" not in normalized_response["Response"] or not isinstance(normalized_response["Response"]["Flights"], list):
                logger.error("Invalid data: No 'Flights' list under 'Response' after normalization.")
                translated = await self.translate_response("No flight data found for filtering. Please perform a flight search first.", language)
                return {"tool": "flight_filter", "agent": "flight", "response": translated}

            # Pass normalized_response to filtering functions
            filtered_flights = smart_filter_flights(user_input, normalized_response)
            final_response = compile_final_response(normalized_response, filtered_flights)

            return {
                "tool": "flight_filter",
                "agent": "flight",
                "response": final_response,
            }
        except Exception as e:
            logger.error(f"Filtering failed: {e}", exc_info=True)
            error_msg = "Failed to apply filters. Please try again or search flights first."
            translated = await self.translate_error_message(language, error_msg)
            return {"tool": "error", "agent": "system", "response": translated}

    async def handle_flight_conversation_internal(self, x):
        """Internal wrapper for async flight conversation handling."""
        if isinstance(x, str):
            return await self.handle_flight_conversation(x)
        return await self.handle_flight_conversation(x.get("input", ""))

    def _save_mcp_response(self, response):
        """Store MCP responses in class variable."""
        try:
            # Convert to JSON if needed
            if isinstance(response, str):
                try:
                    response = json.loads(response)
                except json.JSONDecodeError:
                    response = {"raw_response": response}
            
            self.mcp_response = response
            logger.info("MCP response stored in class variable")
        except Exception as e:
            logger.error(f"Failed to store MCP response: {e}", exc_info=True)

    # async def _agent_driven_mcp_call(self, payload_str: str) -> AsyncGenerator[str, None]:
    #     """Decide which MCP tool to call and yield each response chunk as a JSON string."""
    #     try:
    #         if not self.mcp_tools:
    #             logger.warning("No MCP tools available")
    #             err_response = json.dumps({"error": "No MCP tools available", "flights": []})
    #             self._save_mcp_response(err_response)
    #             yield err_response
    #             return

    #         if isinstance(payload_str, str):
    #             try:
    #                 payload = json.loads(payload_str.strip())
    #             except json.JSONDecodeError as e:
    #                 err_response = json.dumps({"error": f"Invalid JSON payload: {e}"})
    #                 self._save_mcp_response(err_response)
    #                 yield err_response
    #                 return
    #         else:
    #             payload = payload_str

    #         tool_list_str = "\n".join([
    #             f"- {t.name}: {t.description or 'No description'}"
    #             for t in self.mcp_tools
    #         ])

    #         selection_prompt = f"""
    #         You are a tool selector for a travel booking assistant.
    #         You must choose the correct backend MCP tool by analyzing ONLY 
    #         the request payload and the tool descriptions.
    #         Available tools:
    #         {tool_list_str}
    #         Request payload:
    #         {json.dumps(payload, indent=2)}
    #         Decision rules:
    #         - If it involves searching flights (any trip type: ONEWAY or ROUNDTRIP), choose the tool meant for flight search.
    #         - If it involves booking a confirmed flight itinerary, choose the tool for flight booking.
    #         - If it involves hotels or stays, choose the hotel search tool.
    #         - Do not guess based on keywords â€” decide by looking at the payload fields like TripType, DestinationInfo, CabinPreference.
    #         - Reply ONLY with the exact tool name from the list above (case-sensitive).
    #         Tool name:
    #         """

    #         logger.info("Sending payload to LLM for tool selection...")
    #         chain = LLMChain(
    #             prompt=ChatPromptTemplate.from_template("{input}"),
    #             llm=self.llm
    #         )

    #         tool_name_result = await chain.ainvoke({"input": selection_prompt})
    #         tool_name = tool_name_result.get("text", "").strip()
    #         logger.info(f"LLM decided tool: {tool_name}")

    #         selected_tool = next(
    #             (t for t in self.mcp_tools if t.name.strip().lower() == tool_name.lower()),
    #             None
    #         )
    #         if not selected_tool:
    #             err_response = json.dumps({"error": f"LLM chose an invalid tool: '{tool_name}'"})
    #             self._save_mcp_response(err_response)
    #             yield err_response
    #             return

    #         mcp_payload = self._convert_to_mcp_format(payload)
    #         logger.info(f"Sending MCP payload to {selected_tool.name}: {json.dumps(mcp_payload, indent=2)}")

    #         async for chunk in selected_tool.astream({"payload": mcp_payload}):
    #             try:
    #                 # If chunk is dict or a tool response object with .json or similar, convert appropriately
    #                 if isinstance(chunk, dict):
    #                     json_str = json.dumps(chunk, indent=2)
    #                 elif hasattr(chunk, 'json'):
    #                     json_str = json.dumps(chunk.json(), indent=2)
    #                 else:
    #                     # fallback, try parsing string or str()
    #                     try:
    #                         json_obj = json.loads(chunk)
    #                         json_str = json.dumps(json_obj, indent=2)
    #                     except (TypeError, json.JSONDecodeError):
    #                         json_str = json.dumps({"raw_chunk": str(chunk)})
    #                 logger.info(f"Received chunk: {json_str[:500]}...")
    #                 self._save_mcp_response(json_str)
    #                 yield json_str
    #             except Exception as e:
    #                 logger.error(f"Error processing chunk: {e}")
    #                 error_json = json.dumps({"error": str(e)})
    #                 self._save_mcp_response(error_json)
    #                 yield error_json

    #     except Exception as e:
    #         error_json = json.dumps({"error": f"MCP search failed: {e}"})
    #         self._save_mcp_response(error_json)
    #         logger.error(f"MCP call failed: {e}", exc_info=True)
    #         yield error_json
    async def _agent_driven_mcp_call(self, payload_str: str) -> AsyncGenerator[str, None]:
        """Decide which MCP tool to call and yield the response as a JSON string."""
        try:
            if not self.mcp_tools:
                logger.warning("No MCP tools available")
                err_response = json.dumps({"error": "No MCP tools available", "flights": []})
                self._save_mcp_response(err_response)
                yield err_response
                return

            if isinstance(payload_str, str):
                try:
                    payload = json.loads(payload_str.strip())
                except json.JSONDecodeError as e:
                    err_response = json.dumps({"error": f"Invalid JSON payload: {e}"})
                    self._save_mcp_response(err_response)
                    yield err_response
                    return
            else:
                payload = payload_str

            tool_list_str = "\n".join([
                f"- {t.name}: {t.description or 'No description'}"
                for t in self.mcp_tools
            ])

            selection_prompt = f"""
            You are a tool selector for a travel booking assistant.
            You must choose the correct backend MCP tool by analyzing ONLY 
            the request payload and the tool descriptions.
            Available tools:
            {tool_list_str}
            Request payload:
            {json.dumps(payload, indent=2)}
            Decision rules:
            - If it involves searching flights (any trip type: ONEWAY or ROUNDTRIP), choose the tool meant for flight search.
            - If it involves booking a confirmed flight itinerary, choose the tool for flight booking.
            - If it involves hotels or stays, choose the hotel search tool.
            - Do not guess based on keywords â€“ decide by looking at the payload fields like TripType, DestinationInfo, CabinPreference.
            - Reply ONLY with the exact tool name from the list above (case-sensitive).
            Tool name:
            """

            logger.info("Sending payload to LLM for tool selection...")
            chain = LLMChain(
                prompt=ChatPromptTemplate.from_template("{input}"),
                llm=self.llm
            )

            tool_name_result = await chain.ainvoke({"input": selection_prompt})
            tool_name = tool_name_result.get("text", "").strip()
            logger.info(f"LLM decided tool: {tool_name}")

            selected_tool = next(
                (t for t in self.mcp_tools if t.name.strip().lower() == tool_name.lower()),
                None
            )
            if not selected_tool:
                err_response = json.dumps({"error": f"LLM chose an invalid tool: '{tool_name}'"})
                self._save_mcp_response(err_response)
                yield err_response
                return

            mcp_payload = self._convert_to_mcp_format(payload)
            logger.info(f"Sending MCP payload to {selected_tool.name}: {json.dumps(mcp_payload, indent=2)}")

            # Call the tool and get the response
            try:
                # Use ainvoke instead of astream since the tool now returns a single result
                response = await selected_tool.ainvoke({"payload": mcp_payload})
                
                # Check if response is a string or needs conversion
                if isinstance(response, str):
                    json_str = response
                elif isinstance(response, dict):
                    json_str = json.dumps(response, indent=2)
                elif hasattr(response, 'json'):
                    json_str = json.dumps(response.json(), indent=2)
                else:
                    try:
                        json_obj = json.loads(str(response))
                        json_str = json.dumps(json_obj, indent=2)
                    except (TypeError, json.JSONDecodeError):
                        json_str = json.dumps({"raw_response": str(response)})
                
                logger.info(f"Received response: {json_str[:500]}...")
                self._save_mcp_response(json_str)
                yield json_str
                
            except Exception as e:
                logger.error(f"Error calling MCP tool: {e}", exc_info=True)
                error_json = json.dumps({"error": f"MCP tool execution failed: {e}"})
                self._save_mcp_response(error_json)
                yield error_json

        except Exception as e:
            error_json = json.dumps({"error": f"MCP search failed: {e}"})
            self._save_mcp_response(error_json)
            logger.error(f"MCP call failed: {e}", exc_info=True)
            yield error_json

    def _convert_to_mcp_format(self, payload: dict) -> dict:
        """Convert payload to MCP server format."""
        request_data = payload.get("Request", payload)
        context_data = payload.get("Context", {})
        
        return {
            "Context": {
                "UserAgent": context_data.get("UserAgent", "Mozilla/5.0"),
                "TrackingId": context_data.get("TrackingId", "de2ade5e6a0b4c75b44ab079f4f0b0cb"),
                "TransactionId": context_data.get("TransactionId", "3ddf1ed3414146e684c236b69a477b7d"),
                "IpAddress": context_data.get("IpAddress", "172.21.192.1"),
                "CountryCode": context_data.get("CountryCode", "IN")
            },
            "Request": {
                "BookingType": "Guest",
                "TripType": request_data.get("TripType", "ONEWAY"),
                "Currency": request_data.get("Currency", "INR"),
                "Language": request_data.get("Language", "en"),
                "PointOfSale": request_data.get("PointOfSale", "ae"),
                "Market": request_data.get("Market", "ae"),
                "SalesChannel": request_data.get("SalesChannel", "B2C"),
                "DestinationInfo": request_data.get("DestinationInfo", []),
                "Pax": request_data.get("Pax", {"Adult": 1, "Child": 0, "Infant": 0}),
                "Filters": request_data.get("Filters", {
                    "CabinPreference": "Any",
                    "StopOver": [0, 1, 2],
                    "Airlines": [],
                    "RecommendedFlights": []
                })
            }
        }

    def _setup_agent(self):
        """Initialize the main agent with enhanced tool selection capabilities."""
        if not hasattr(self, 'flight_conversation_tool') or not hasattr(self, 'intelligent_mcp_tool'):
            logger.error("Tools not properly initialized")
            return
            
        all_tools = [
            self.flight_conversation_tool,
            self.intelligent_mcp_tool,
        ]

        agent_prompt = """
        You are a multilingual flight booking assistant with capabilities for conversation handling and intelligent flight search.
        
        Tool Usage Guidelines:
        1. Use FlightConversation for all user interactions, collecting flight details, and generating confirmations
        2. Use IntelligentFlightSearch ONLY when user confirms their flight details
        3. The IntelligentFlightSearch tool will automatically analyze the payload and select the right MCP tool
        4. Always ensure flight parameters are complete before triggering search
        5. When IntelligentFlightSearch returns JSON data, return it as-is without converting to natural language
        
        Required flight parameters: departure_city, destination_city, departure_date, flight_type, class
        For round trips: also need return_date
        
        IMPORTANT: When you receive JSON response from IntelligentFlightSearch, return it directly without modification.
        """

        try:
            self.agent = initialize_agent(
                tools=all_tools,
                llm=self.llm,
                agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                memory=self.memory,
                verbose=True,
                agent_kwargs={
                    "prefix": agent_prompt
                }
            )
        except Exception as e:
            logger.error(f"Failed to initialize agent: {e}", exc_info=True)
            self.agent = None

    def _normalize_text(self, text: str) -> str:
        """Normalize text by lowercasing, unifying quotes, and collapsing whitespace."""
        return " ".join(text.replace('"', "'").split()).lower()

    def _build_prompt_with_recommendations(self, 
                                       memory: Optional[ConversationBufferMemory], 
                                       extra_instructions: str, 
                                       language: str,
                                       user_id: str,
                                       profile_id: str,
                                       flight_params: dict,
                                       user_input: str = "",
                                       session_id: str = "default") -> ChatPromptTemplate:
        """Build conversation prompt with personalized recommendations (completely redesigned)"""

        # Initialize rejected recommendations for this session if not exists
        if session_id not in self.rejected_recommendations:
            self.rejected_recommendations[session_id] = {}

        suggestion = {"text": "", "candidate": {}, "priority": "none"}
        if self.recommendation_engine:
            try:
                suggestion = self.recommendation_engine.get_personalized_suggestions(
                    user_id, profile_id, flight_params, user_input, session_id
                )
                logger.info(f"Generated recommendation for user {user_id}: {suggestion}")
            except Exception as e:
                logger.error(f"Error generating recommendations: {e}")

        # Build recommendation instruction with complete flow control
        recommendation_instruction = ""
        if suggestion['text'] and suggestion['priority'] != "none":
            required_fields = ['departure_city', 'destination_city', 'flight_type', 'class']
            missing_fields = [field for field in required_fields if not flight_params.get(field)]
            
            recommendation_instruction = f"""
FLIGHT RECOMMENDATION SYSTEM - ACTIVE:

Current Recommendation: "{suggestion['text']}"
Suggested Values: {json.dumps(suggestion['candidate'])}
Priority: {suggestion['priority']}
Missing Fields: {missing_fields}

CRITICAL RECOMMENDATION FLOW RULES:

1. GREETING HANDLING:
   - For greetings (hello, hi, good morning), respond warmly and ask how to help
   - Do NOT provide recommendations for greetings

2. RECOMMENDATION PRIORITY ORDER:
   - FIRST: departure_city and destination_city (can suggest both together)
   - SECOND: flight_type (one-way vs round trip)  
   - THIRD: class (economy vs business)

3. USER RESPONSE HANDLING:
   a) ACCEPTANCE (yes, sure, confirm, sounds good, okay):
      - Apply the suggested values immediately
      - IMMEDIATELY check for next missing field and provide next recommendation
      - Continue until all fields complete

   b) REJECTION (no, different, not correct, wrong):
      - Mark suggested values as rejected for this session
      - Ask for that specific detail manually (no suggestion)
      - After user provides manual detail, IMMEDIATELY continue with next missing field recommendation

   c) MANUAL DETAILS PROVIDED:
      - Extract and save the provided details
      - IMMEDIATELY check remaining missing fields and provide next recommendation

4. CONTINUOUS FLOW EXAMPLES:
   
   Scenario: "I want to fly"
   Bot: "Based on your travel history, you often fly from Delhi to Mumbai. Would you like to search for this route?"
   User: "Yes" â†’ Apply both cities â†’ Check missing: flight_type, class
   Bot: "You usually book round trip flights. Should I search for round trip flights?"
   User: "Yes" â†’ Apply flight_type â†’ Check missing: class  
   Bot: "You typically prefer business class. Would you like business class for this trip?"

   Scenario: "I want to fly from Delhi"  
   Bot: "You often travel to Mumbai. Is this your destination from Delhi?"
   User: "Yes" â†’ Apply destination â†’ Check missing: flight_type, class
   Bot: "You usually book round trip flights. Should I search for round trip flights?"

5. REJECTION HANDLING:
   User: "No, I want to go somewhere else"
   Bot: "Which city would you like to travel to from Delhi?" (no suggestion, manual ask)
   User: "Bangalore" â†’ Extract destination â†’ Check missing: flight_type, class  
   Bot: "You usually book round trip flights. Should I search for round trip flights?"

6. FIELD COMPLETION CHECK:
   - After EVERY user response, check what fields are still missing
   - If any fields missing â†’ provide immediate recommendation for next field
   - NEVER stop until all required fields complete

7. REJECTED VALUES TRACKING:
   Previously rejected: {json.dumps(self.rejected_recommendations.get(session_id, {}))}
   - Never suggest previously rejected values
   - Track rejections per session

MANDATORY: After ANY user input that provides details or responses to recommendations, 
IMMEDIATELY analyze missing fields and provide the next recommendation in the sequence.
DO NOT wait for the user to ask - proactively guide them through completion.
"""

        base_prompt = f"""
You are a multilingual, friendly, and professional flight search assistant powered by AI.
Your job is to gather all required flight details step-by-step in a natural, conversational flow.

Detected language: {language}  
IMPORTANT: Respond exclusively in this language for conversational text.
Field names (e.g., "Departure city", "Flight type") and values (e.g., "Delhi (DEL)", "One-way") must remain in English.

{recommendation_instruction}

CONVERSATION RULES:
- Follow the recommendation flow rules strictly
- For greetings, respond warmly without recommendations
- Extract flight details from user input automatically
- Always check missing fields after each response
- Provide immediate next recommendation for missing fields
- Present confirmation only when ALL required fields are complete

When all mandatory details are gathered, present the final confirmation in the detected language with this exact format:

The final confirmed details of the flight searching are (translated to {language}):
- Departure city: <departure_city> (<IATA>)
- Destination city: <destination_city> (<IATA>)
- Departure date: <departure_date>
- Return date: <return_date or N/A>
- Flight type: <One-way or Round trip>
- Class: <Economy or Business>
- Passengers: <X adults, Y children, Z infants>

Then ask (in {language}):
If language is English: "Please type 'yes', 'confirm', or 'proceed' if you're satisfied with the above details. If not, you can update the information provided."
Otherwise translate this sentence naturally.
""" + "\n\n".join([
            self.prompt_manager.greeting_handler(),
            self.prompt_manager.flight_intent_response(),
            self.prompt_manager.get_flight_prompt_combined(),
            self.prompt_manager.date_extract(),
            self.prompt_manager.out_of_scope_rules(),
            self.prompt_manager.safety_rules(),
            self.prompt_manager.assistant_tone()
        ])

        if extra_instructions:
            base_prompt += "\n\n" + extra_instructions

        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=f"Respond EXCLUSIVELY in {language}. Ensure natural flow.\n\n{base_prompt}"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ])

        return prompt

    async def _is_confirmation_via_llm(self, user_input: str, detected_language: str = "en") -> bool:
        """Use the LLM to determine if the message is a confirmation in the detected language."""
        confirmation_prompt = f"""
        You are an intent detection assistant for a flight booking system.
        
        User message: "{user_input}"
        Detected language: {detected_language} (ISO 639-1 code)
        
        Determine if the user is confirming that they are satisfied with a provided recommendation (e.g., departure city, destination city, flight type, or class) and wants to proceed with it. 
        For English, look for phrases like "yes", "confirm", "proceed", "looks good", "sure", "okay", or similar.
        For other languages, consider common confirmation phrases (e.g., for Arabic ('ar'): "Ù†Ø¹Ù…", "ØªØ£ÙƒÙŠØ¯", "Ù…ÙˆØ§ÙÙ‚"; for Spanish ('es'): "sÃ­", "de acuerdo", "confirmar").
        
        Reply with ONLY one word: YES or NO
        """
        try:
            chain = LLMChain(
                prompt=ChatPromptTemplate.from_template(confirmation_prompt),
                llm=self.llm
            )
            result = await chain.ainvoke({"input": user_input})
            return result.get("text", "").strip().upper().startswith("Y")
        except Exception as e:
            logger.error(f"LLM confirmation detection failed: {e}", exc_info=True)
            return False
        


   

    async def _handle_recommendation_acceptance(self, 
                                          user_input: str, 
                                          current_params: dict,
                                          user_id: str,
                                          profile_id: str,
                                          detected_language: str,
                                          session_id: str = "default") -> dict:
        """Enhanced recommendation handling with complete flow logic"""
        
        logger.info(f"Processing user input: '{user_input}' with current params: {current_params}")
        
        if not self.recommendation_engine:
            return current_params
        
        async def _extract_flight_params_from_input(user_input: str, current_params: dict) -> list:
            """Extract flight parameters from user input and return updated fields"""
            try:
                result = await self.extraction_chain.ainvoke({"input": user_input})
                raw_output = result.get("text", "").strip()

                # Log raw output for debugging
                if not raw_output:
                    logger.warning("LLM extraction returned empty output.")
                    extracted = {}
                else:
                    # Try to extract JSON block if LLM wraps it in text
                    json_match = re.search(r"\{.*\}", raw_output, re.DOTALL)
                    if json_match:
                        raw_json_str = json_match.group(0)
                    else:
                        raw_json_str = raw_output

                    try:
                        extracted = json.loads(raw_json_str)
                        if not isinstance(extracted, dict):
                            logger.warning(f"Extracted JSON is not a dict: {type(extracted)}")
                            extracted = {}
                    except json.JSONDecodeError as je:
                        logger.error(f"Failed to parse LLM JSON output. Raw: {repr(raw_output)} | Error: {je}")
                        extracted = {}

                # updated_fields = []
                # for key, value in extracted.items():
                #     if value is not None:
                #         current_params[key] = value
                #         updated_fields.append(key)
                updated_fields = []
                for key, value in extracted.items():
                    if value is not None:
                    # Handle date fields with proper parsing
                        if key in ['departure_date', 'return_date'] and value:
                            try:
                                #Use existing _convert_date_to_api_format method
                                formatted_date = self._convert_date_to_api_format(value)
                                current_params[key] = formatted_date
                                updated_fields.append(key)
                            except ValueError:
                                logger.warning(f"Could not parse date: {value}")
                                continue
                        else:
                            current_params[key] = value
                            updated_fields.append(key)

                # Clean up rejected recommendations for successfully extracted fields
                session_id = current_params.get("session_id", "default")
                if session_id in self.rejected_recommendations:
                    for field in updated_fields:
                        self.rejected_recommendations[session_id].pop(field, None)

            except Exception as e:
                logger.error(f"Extraction failed: {e}", exc_info=True)
                extracted = {}
                updated_fields = []
                    

        try:
            # STEP 1: Extract explicit parameters from user input first
            updated_fields = await _extract_flight_params_from_input(user_input, current_params)
            logger.info(f"Extracted fields from input: {updated_fields}")
            
            # STEP 2: Get current recommendation based on updated params
            suggestion = self.recommendation_engine.get_personalized_suggestions(
                user_id, profile_id, current_params, user_input, session_id
            )
            self.current_recommendation = suggestion
            logger.info(f"Generated suggestion: {suggestion}")
            
            # STEP 3: Determine user response type
            is_acceptance = await self._is_confirmation_via_llm(user_input, detected_language)
            is_rejection = self.recommendation_engine._is_rejection(user_input)
            is_opt_out = self.recommendation_engine._is_opt_out_request(user_input)
            is_greeting = self.recommendation_engine._is_greeting(user_input)
            
            logger.info(f"User response analysis - Accept: {is_acceptance}, Reject: {is_rejection}, Opt-out: {is_opt_out}, Greeting: {is_greeting}")
            
            # STEP 4: Handle different response types
            if is_greeting:
                # Handle greetings without recommendations
                logger.info("Greeting detected - no recommendations applied")
                current_params.pop('active_recommendation', None)
                return current_params
                
            elif is_opt_out:
                # User opts out of recommendations
                logger.info(f"User opted out of recommendations for session {session_id}")
                self.recommendation_engine.clear_session_opt_out(session_id)
                current_params.pop('active_recommendation', None)
                return current_params
                
            elif is_acceptance and suggestion.get('candidate') and suggestion.get('priority') in ['high', 'medium', 'low']:
                # User accepts the recommendation
                logger.info(f"User accepted recommendation: {suggestion['candidate']}")
                for key, value in suggestion['candidate'].items():
                    current_params[key] = value
                current_params.pop('active_recommendation', None)
                
            elif is_rejection and suggestion.get('candidate'):
                # User rejects the recommendation
                logger.info(f"User rejected recommendation: {suggestion['candidate']}")
                if session_id not in self.rejected_recommendations:
                    self.rejected_recommendations[session_id] = {}
                for key, value in suggestion['candidate'].items():
                    self.rejected_recommendations[session_id][key] = value
                current_params.pop('active_recommendation', None)
            
            # STEP 5: Always check for missing fields and generate next recommendation
            required_fields = ['departure_city', 'destination_city', 'flight_type', 'class']
            missing_fields = [field for field in required_fields if not current_params.get(field)]
            
            logger.info(f"Missing fields after processing: {missing_fields}")
            
            # Generate fresh recommendation if there are missing fields and not a greeting or opt-out
            if missing_fields and not is_greeting and not is_opt_out:
                fresh_suggestion = self.recommendation_engine.get_personalized_suggestions(
                    user_id, profile_id, current_params, "", session_id  # Empty input for fresh context
                )
                
                if fresh_suggestion.get('text') and fresh_suggestion.get('priority') != 'none':
                    current_params['active_recommendation'] = {
                        'text': fresh_suggestion['text'],
                        'candidate': fresh_suggestion['candidate'],
                        'priority': fresh_suggestion['priority'],
                        'presented': False
                    }
                    logger.info(f"Generated fresh recommendation: {fresh_suggestion['text']}")
                else:
                    logger.info("No valid fresh recommendation available")
            else:
                logger.info("All required fields complete or special case - no further recommendations")
                current_params.pop('active_recommendation', None)
            
            logger.info(f"Final params after recommendation handling: {current_params}")
            return current_params
            
        except Exception as e:
            logger.error(f"Error handling recommendation acceptance: {e}", exc_info=True)
            current_params.pop('active_recommendation', None)
            return current_params

    async def handle_flight_conversation(self, user_input: str, language: str = "en",org_id:str="default_orgid",user_id: str = "default_user", 
            profile_id:str="default_profile",session_id: str = "default_session", memory: Optional[ConversationBufferMemory] = None) -> AsyncGenerator[dict, None]:
        """Handle conversation with integrated recommendations; if confirmed, stream backend responses to the user."""
        # Wait for initialization if not complete
        max_wait_time = 10  # seconds
        wait_interval = 0.1
        elapsed = 0

        # Store the current recommendation state
        self.current_recommendation = None

        while not self._initialized and elapsed < max_wait_time:
            await asyncio.sleep(wait_interval)
            elapsed += wait_interval

        if not self._initialized:
            logger.error("MCPFlightTools not properly initialized")
            yield {
                "tool": "FlightConversation",
                "agent": "flight",
                "response": "Service temporarily unavailable. Please try again later.",
                "response_type": "text"
            }
            return

        if memory is None:
            memory = self.memory

        # Reset recommendations for new session
        self.reset_session_recommendations(session_id)

        # Detect language from user input
        detected_language = await self.detect_language(user_input)
        logger.info(f"Detected language: {detected_language}")

        # Get current flight parameters from memory
        flight_params = self.get_flight_params_from_memory(memory)
        
        # Handle recommendation acceptance BEFORE building prompt (updated to include session_id)
        if self.recommendation_engine:
            flight_params = await self._handle_recommendation_acceptance(
                user_input, flight_params, user_id, profile_id, detected_language, session_id
            )
            # Save updated flight params back to memory as JSON string
            try:
                memory.save_context(
                    {"input": "flight_params_update"},
                    {"output": f"flight_params:{json.dumps(flight_params)}"}
                )
                logger.info("Flight params saved to memory")
            except Exception as e:
                logger.warning(f"Failed to save flight params to memory: {e}")

        # Build prompt with recommendations (updated to include user_input and session_id)
        extra = ""  # Add any extra instructions if needed
        prompt = self._build_prompt_with_recommendations(
            memory, extra, detected_language, user_id, profile_id, flight_params, user_input, session_id
        )
        
        try:
            chain = LLMChain(prompt=prompt, llm=self.llm, memory=memory)
            response = await chain.ainvoke({"input": user_input})
            response = response.get("text", "")
        except Exception as e:
            logger.error(f"Error in LLM chain execution: {e}", exc_info=True)
            error_msg = await self.translate_response("I apologize, but I'm having trouble processing your request. Please try again.", detected_language)
            yield {
                "tool": "FlightConversation",
                "agent": "flight",
                "response": error_msg,
                "response_type": "text"
            }
            return

        # Fallback translation if response is not in the detected language
        if detected_language != "en" and not await self._is_response_in_language(response, detected_language):
            response = await self.translate_response(response, detected_language)

        # Append confirmation message only if not already present
        if "- Departure city:" in response:
            confirmation_message = await self.translate_confirmation_message(detected_language)
            if self._normalize_text(confirmation_message) not in self._normalize_text(response):
                response += f"\n\n{confirmation_message}"

        self._update_flight_params_in_memory(response, memory)
        flight_params = self.get_flight_params_from_memory(memory)
        self._enhance_flight_params(flight_params, user_input)

        memory.chat_memory.add_user_message("flight_params_update")
        memory.chat_memory.add_ai_message(f"flight_params:{json.dumps(flight_params)}")

        if await self.should_build_payload(user_input, memory):
            try:
                payload = self._build_flight_payload(flight_params, detected_language)
                logger.info(f"Built MCP payload: {json.dumps(payload, indent=2)}")
                memory.chat_memory.add_user_message("payload_ready_for_agent")
                memory.chat_memory.add_ai_message(f"flight_payload_ready:{json.dumps(payload)}")

                # Stream responses from _agent_driven_mcp_call
                async for search_response_str in self._agent_driven_mcp_call(json.dumps(payload)):
                    logger.info(f"Raw backend chunk: {repr(search_response_str)}")
                    
                    try:
                        search_response = json.loads(search_response_str)
                        # Handle "No flights found" error gracefully
                        if isinstance(search_response, dict) and search_response.get("status") == "error" and "No flights found" in search_response.get("message", ""):
                            error_message = await self.translate_response(
                                "No flights found for the specified route and dates. Please try different dates or destinations.",
                                detected_language
                            )
                            yield {
                                "tool": "FlightConversation",
                                "agent": "flight",
                                "response": {"error": error_message},
                                "response_type": "json"
                            }
                            return
                        # Yield each chunk to the user
                        yield {
                            "tool": "FlightConversation",
                            "agent": "flight",
                            "response": search_response,
                            "response_type": "json"
                        }
                    except json.JSONDecodeError:
                        yield {
                            "tool": "FlightConversation",
                            "agent": "flight",
                            "response": {"raw_response": search_response_str},
                            "response_type": "json"
                        }
                if self.db_manager and self.intelligent_mcp_tool:
                    logger.info(f"Saving session data for user {user_id}, session {session_id}")
                    save_payload = {
                        "command": "save_session_data",
                        "org_id": org_id,
                        "profile_id": profile_id,
                        "user_id": user_id,
                        "session_id": session_id,

                        "data": {
                            "user_input": user_input,
                            "bot_response": search_response,
                            "flight_params": flight_params,
                        },
                    }
                    try:
                        await self.db_manager.save_session_data(save_payload)
                        logger.info(f"Session data saved successfully for session {session_id}")
                    except Exception as e:
                        logger.error(f"Failed to save session data: {e}", exc_info=True)

            except Exception as e:
                logger.error(f"Flight search failed: {e}", exc_info=True)
                error_message = await self.translate_response(f"Flight search failed: {str(e)}", detected_language)
                self._save_mcp_response({"error": error_message})
                yield {
                    "tool": "FlightConversation",
                    "agent": "flight",
                    "response": {"error": error_message},
                    "response_type": "json"
                }
                return

        else:
            yield {
                "tool": "FlightConversation",
                "agent": "flight",
                "response": response,
                "response_type": "text",
                "payload": {"flight_params": flight_params}  # Include flight_params here
            }

    async def _is_response_in_language(self, response: str, language: str) -> bool:
        """Check if the response is in the expected language using LLM."""
        check_prompt = f"""
        You are a language detection assistant. Determine if the following response is written in the specified language ({language}) using its ISO 639-1 code.

        Response: "{response}"

        Reply with ONLY one word: YES or NO
        """
        try:
            chain = LLMChain(
                prompt=ChatPromptTemplate.from_template(check_prompt),
                llm=self.llm
            )
            result = await chain.ainvoke({"input": ""})
            return result.get("text", "").strip().upper() == "YES"
        except Exception as e:
            logger.error(f"Language check failed for response: {e}", exc_info=True)
            return False

    async def translate_error_message(self, language: str, message: str) -> str:
        """Translate error messages to the detected language."""
        return await self.translate_response(message, language)

    async def call_mcp_tool_intelligently(self, payload_str: str) -> AsyncGenerator[str, None]:
        """Async-safe MCP call with LLM tool selection."""
        try:
            if not payload_str or not payload_str.strip():
                err_response = json.dumps({"error": "Empty payload provided", "flights": []})
                self._save_mcp_response(err_response)
                yield err_response
                return

            logger.info(f"Raw payload received: {repr(payload_str)}")
            async for result in self._agent_driven_mcp_call(payload_str):
                yield result
        except Exception as e:
            error_json = json.dumps({"error": f"MCP search failed: {e}"})
            self._save_mcp_response(error_json)
            logger.error(f"MCP call failed: {e}", exc_info=True)
            yield error_json

    def _enhance_flight_params(self, flight_params: dict, user_input: str):
        """Enhanced method to detect trip type and class from user input."""
        user_input_lower = user_input.lower()
        
        if any(word in user_input_lower for word in ["round trip", "return", "back", "both ways", "roundtrip"]):
            flight_params["flight_type"] = "Round trip"
        elif any(word in user_input_lower for word in ["one way", "oneway", "single", "just going"]):
            flight_params["flight_type"] = "One-way"
            flight_params["return_date"] = "N/A"
            
        if any(word in user_input_lower for word in ["business", "first class", "premium", "business class"]):
            flight_params["class"] = "Business"
        elif any(word in user_input_lower for word in ["economy", "coach", "standard", "economy class"]):
            flight_params["class"] = "Economy"

    # def _convert_date_to_api_format(self, date_str: str) -> str:
    #     """Convert human-readable date to API format (YYYY-MM-DD)."""
    #     if not date_str or date_str == "N/A":
    #         return date_str
            
    #     try:
    #         cleaned_date = re.sub(r'(\d+)(st|nd|rd|th)', r'\1', date_str)
    #         parsed_date = parser.parse(cleaned_date)
    #         return parsed_date.strftime("%Y-%m-%d")
            
    #     except Exception as e:
    #         logger.error(f"Date parsing failed for '{date_str}': {e}")
    #         raise ValueError(f"Invalid date format: {date_str}")
    
    def _convert_date_to_api_format(self, date_str: str) -> str:
        """Convert human-readable date to API format (YYYY-MM-DD)."""
        if not date_str or date_str == "N/A":
            return date_str
        
        try:
            cleaned_date = re.sub(r'(\d+)(st|nd|rd|th)', r'\1', date_str)
            parsed_date = parser.parse(cleaned_date)
        
        # If the parsed date is in the past, assume next year
            current_date = datetime.now()
            if parsed_date.date() < current_date.date():
                parsed_date = parsed_date.replace(year=current_date.year + 1)
            
            return parsed_date.strftime("%Y-%m-%d")
        
        except Exception as e:
            logger.error(f"Date parsing failed for '{date_str}': {e}")
            raise ValueError(f"Invalid date format: {date_str}")

    def _build_flight_payload(self, flight_params: dict, language: str) -> dict:
        """Build flight search payload from parameters with enhanced handling."""
        required_fields = ["departure_city", "destination_city", "departure_date", "flight_type", "class"]
        missing_fields = [field for field in required_fields if not flight_params.get(field)]
        
        tracking_id = "de2ade5e6a0b4c75b44ab079f4f0b0cb"
        transaction_id = "3ddf1ed3414146e684c236b69a477b7d"
        
        if missing_fields:
            raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

        flight_params.setdefault("adults", 1)
        flight_params.setdefault("children", 0)
        flight_params.setdefault("infants", 0)

        def split_city_code(text):
            m = re.match(r"(.+?)\s*\((.*?)\)", text.strip())
            return m.group(2).strip().upper() if m else text.strip()[:3].upper()

        try:
            dep_code = split_city_code(flight_params["departure_city"])
            dst_code = split_city_code(flight_params["destination_city"])
            if not (dep_code and dst_code and len(dep_code) == 3 and len(dst_code) == 3):
                raise ValueError("Invalid city code format")
        except Exception as e:
            logger.error(f"Error parsing city codes: {e}")
            raise ValueError(f"Error parsing city information: {str(e)}")

        trip_type = "ROUNDTRIP" if "round" in flight_params["flight_type"].lower() else "ONEWAY"

        cabin_pref = "Any"
        if "business" in flight_params["class"].lower():
            cabin_pref = "Business"
        elif "economy" in flight_params["class"].lower():
            cabin_pref = "Economy"
        elif "first" in flight_params["class"].lower():
            cabin_pref = "First"

        departure_date_formatted = self._convert_date_to_api_format(flight_params["departure_date"])
        if not departure_date_formatted or departure_date_formatted == "N/A":
            raise ValueError("Invalid departure date")

        dest_info = [{
            "OriginCode": dep_code,
            "DestinationCode": dst_code,
            "DepartureDate": departure_date_formatted
        }]

        if trip_type == "ROUNDTRIP" and flight_params.get("return_date") not in [None, "", "N/A"]:
            return_date_formatted = self._convert_date_to_api_format(flight_params["return_date"])
            if not return_date_formatted or return_date_formatted == "N/A":
                raise ValueError("Invalid return date for round trip")
            dest_info.append({
                "OriginCode": dst_code,
                "DestinationCode": dep_code,
                "DepartureDate": return_date_formatted
            })

        filters_block = {
            "CabinPreference": cabin_pref,
            "StopOver": [0, 1, 2],
            "Airlines": [],
            "RecommendedFlights": []
        }
        if trip_type == "ROUNDTRIP":
            filters_block["ModeOfContent"] = "PACKAGE"

        request_block = {
            "BookingType": "Guest",
            "TripType": trip_type,
            "Currency": "INR",
            "Language": language.lower(),
            "PointOfSale": "ae",
            "Market": "ae",
            "SalesChannel": "B2C",
            "DestinationInfo": dest_info,
            "Pax": {
                "Adult": int(flight_params["adults"]),
                "Child": int(flight_params.get("children", 0)),
                "Infant": int(flight_params.get("infants", 0))
            },
            "Filters": filters_block
        }
        
        return {
            "Context": {
                "UserAgent": "Mozilla/5.0",
                "TrackingId": tracking_id,
                "TransactionId": transaction_id,
                "IpAddress": "172.21.192.1",
                "CountryCode": "IN"
            },
            "Request": request_block
        }

    def extract_bullet_summary(self, response: str) -> dict:
        """Extract flight parameters from LLM response with enhanced trip type and class detection."""
        try:
            extracted = {}
            for line in response.splitlines():
                line = line.strip()
                if line.startswith("- Departure city:"):
                    extracted["departure_city"] = line.split(":", 1)[1].strip()
                elif line.startswith("- Destination city:"):
                    extracted["destination_city"] = line.split(":", 1)[1].strip()
                elif line.startswith("- Departure date:"):
                    extracted["departure_date"] = line.split(":", 1)[1].strip()
                elif line.startswith("- Return date:"):
                    extracted["return_date"] = line.split(":", 1)[1].strip()
                elif line.startswith("- Flight type:"):
                    extracted["flight_type"] = line.split(":", 1)[1].strip()
                elif line.startswith("- Class:"):
                    extracted["class"] = line.split(":", 1)[1].strip()
                elif line.startswith("- Passengers:"):
                    passengers = line.split(":", 1)[1].strip()
                    parts = passengers.split(",")
                    for part in parts:
                        part = part.strip().lower()
                        match = re.search(r"\d+", part)
                        if match:
                            count = int(match.group())
                            if "adult" in part:
                                extracted["adults"] = count
                            elif "child" in part:
                                extracted["children"] = count
                            elif "infant" in part:
                                extracted["infants"] = count

            if not extracted.get("departure_city") or not extracted.get("departure_date"):
                return {}

            extracted.setdefault("adults", 1)
            extracted.setdefault("children", 0)
            extracted.setdefault("infants", 0)

            if "flight_type" in extracted:
                if "round" in extracted["flight_type"].lower():
                    extracted["flight_type"] = "Round trip"
                else:
                    extracted["flight_type"] = "One-way"
                    if extracted.get("return_date") in [None, "", "N/A"]:
                        extracted["return_date"] = "N/A"

            if "class" in extracted:
                if "business" in extracted["class"].lower():
                    extracted["class"] = "Business"
                else:
                    extracted["class"] = "Economy"

            return extracted

        except Exception:
            logger.exception("Failed to parse bullet summary")
            return {}

    def _update_flight_params_in_memory(self, response: str, memory: ConversationBufferMemory):
        """Update flight parameters in memory from LLM response."""
        extracted = self.extract_bullet_summary(response)
        if extracted:
            try:
                vars = memory.load_memory_variables({})
                current_params_str = vars.get("flight_params", "{}")

                try:
                    current_params = json.loads(current_params_str)
                except json.JSONDecodeError:
                    current_params = {}

                current_params.update(extracted)

                memory.chat_memory.add_user_message("flight_params_update")
                memory.chat_memory.add_ai_message(f"flight_params:{json.dumps(current_params)}")

                try:
                    memory.save_context(
                        {"input": "flight_params_storage"},
                        {"output": f"flight_params:{json.dumps(current_params)}"}
                    )
                except Exception as save_error:
                    logger.warning(f"save_context failed, but chat_memory updated: {save_error}")

                logger.info(f"Flight parameters updated in memory: {current_params}")

            except Exception as e:
                logger.error(f"Error updating flight params in memory: {e}")

    def get_flight_params_from_memory(self, memory: ConversationBufferMemory) -> dict:
        """Get flight parameters from memory."""
        try:
            vars = memory.load_memory_variables({})
            flight_params_str = vars.get("flight_params", "{}")

            if not flight_params_str or flight_params_str == "{}":
                if hasattr(memory, 'chat_memory') and hasattr(memory.chat_memory, 'messages'):
                    for message in reversed(memory.chat_memory.messages):
                        if hasattr(message, 'content') and "flight_params:" in str(message.content):
                            try:
                                params_json = str(message.content).split("flight_params:", 1)[1]
                                flight_params = json.loads(params_json)
                                return flight_params
                            except (json.JSONDecodeError, IndexError):
                                continue

            try:
                flight_params = json.loads(flight_params_str)
                return flight_params
            except json.JSONDecodeError:
                return {}

        except Exception as e:
            logger.error(f"Error getting flight params from memory: {e}")
            return {}

    async def should_build_payload(self, user_input: str, memory: ConversationBufferMemory) -> bool:
        """Check if we should build payload based on LLM confirmation and completeness of details."""
        detected_language = await self.detect_language(user_input)
        is_confirmation = await self._is_confirmation_via_llm(user_input, detected_language)
        if not is_confirmation:
            return False

        flight_params = self.get_flight_params_from_memory(memory)
        required_keys = ["departure_city", "destination_city", "departure_date", "flight_type", "class"]
        return all(flight_params.get(key) for key in required_keys)
    
    async def close(self):
        """Close MCP client connection."""
        if self.mcp_client:
            try:
                await self.mcp_client.close()
            except Exception as e:
                logger.error(f"Error closing MCP client: {e}", exc_info=True)