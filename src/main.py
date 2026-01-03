import asyncio
import logging
import sys
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os
import warnings
from langchain.memory import ConversationBufferMemory
from services.prompt import FlightPromptManager
from agents.planner_agent import PlannerAgent
from agents.flight_tool import MCPFlightTools
from langchain_google_genai import ChatGoogleGenerativeAI
from services.DB import DatabaseManager
from langchain_mcp_adapters.client import MultiServerMCPClient

# --- Setup environment ---
warnings.filterwarnings("ignore")
load_dotenv()
sys.stdout.reconfigure(encoding="utf-8")

# Configure logging
logger = logging.getLogger("flightbot")
logger.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
# print("key:", os.getenv("GOOGLE_API_KEY"))

file_handler = logging.FileHandler("flightbot.log", encoding="utf-8")
# file_handler = logging.FileHandler("/app/logs/flightbot.log", encoding="utf-8")
file_handler.setFormatter(formatter)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(console_handler)

# FastAPI app
app = FastAPI()
origins = [
    "http://localhost:9000",
    "https://saas.qa.ui.musafirbiz.com",
    "http://localhost:9002",
    "https://saas.qa.flight.ui.musafirbiz.com",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load environment variables
mongo_uri = os.getenv("MONGODB_URI")
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    logger.error("GOOGLE_API_KEY not found. Please set in .env.")
    raise RuntimeError("GOOGLE_API_KEY is required")
if not mongo_uri:
    logger.error("MONGODB_URI not found in .env")
    raise RuntimeError("MONGODB_URI is required")

# Initialize database and LLM
db_manager = DatabaseManager(mongo_uri)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    convert_system_message_to_human=True,
    api_key=google_api_key,
)
prompt_manager = FlightPromptManager()
planner_agent = PlannerAgent(llm)

# Session state store
session_states = {}

# MCP client globals
mcp_client = None
mcp_tools = None
db_save_tool = None


async def initialize_mcp_client():
    """
    Initialize MCP client and retrieve tools.
    """
    global mcp_client, mcp_tools, db_save_tool
    if mcp_client is None:
        mcp_client = MultiServerMCPClient(
            {
                "DatabaseOperations": {
                    "url": "http://127.0.0.1:9002/mcp",
                    "transport": "streamable_http",
                }
            }
        )
        mcp_tools = await mcp_client.get_tools()
        for tool in mcp_tools:
            if tool.name.lower() == "database_operations":
                db_save_tool = tool
                logger.info("DatabaseOperations tool initialized")
    return mcp_client, mcp_tools, db_save_tool


@app.websocket("/ws/flightbot")
async def websocket_flightbot(websocket: WebSocket):
    await websocket.accept()
    session_id = None

    # ✅ Ensure MCP tools initialized per connection
    await initialize_mcp_client()

    # ✅ Save function scoped inside websocket
    async def save_session_data(org_id, user_id, profile_id, session_id, user_input, bot_response, flight_params):
        if db_save_tool is None:
            logger.warning("DB save tool not initialized; skipping save")
            return {"status": "error", "message": "DB save tool not initialized"}

        save_payload = {
            "command": "save_session",
            "org_id": org_id,
            "user_id": user_id,
            "profile_id": profile_id,
            "session_id": session_id,
            "data": {
                "user_input": user_input,
                "bot_response": bot_response,
                "flight_params": flight_params,
            },
        }
        try:
            response_str = await db_save_tool.ainvoke({"payload": save_payload})
            response = json.loads(response_str)
            logger.info(f"Session saved successfully: {response}")
            return response
        except Exception as e:
            logger.error(f"Failed to save session data: {e}", exc_info=True)
            return {"status": "error", "message": str(e)}

    try:
        while True:
            data = await websocket.receive_json()
            org_id = data.get("org_id", "default")
            user_id = data.get("user_id", "default")
            profile_id = data.get("profile_id", "default")
            session_id = data.get("session_id", "default")
            user_input = data.get("message", "").strip()
      
            logger.info(f"Session: {session_id}, User: {user_id}, Message: {user_input}")

            if not user_input:
                await websocket.send_json({"error": "Message cannot be empty"})
                continue

            # Initialize session state
            if session_id not in session_states:
                try:
                    flight_tools = MCPFlightTools(llm, prompt_manager, db_manager=db_manager)
                    session_states[session_id] = {
                        "memory": ConversationBufferMemory(return_messages=True),
                        "main_intent": None,
                        "sub_intent": None,
                        "language": None,
                        "flight_tools": flight_tools,
                    }
                except Exception as e:
                    logger.error(f"Failed to initialize MCPFlightTools: {e}", exc_info=True)
                    await websocket.send_json(
                        {
                            "tool": "error",
                            "agent": "system",
                            "response": "Failed to initialize flight tools. Please try again.",
                        }
                    )
                    continue

            state = session_states[session_id]
            memory = state["memory"]
            stored_main_intent = state["main_intent"]
            stored_sub_intent = state["sub_intent"]
            flight_tools = state["flight_tools"]

            # Detect language if not set yet
            if not state["language"]:
                try:
                    detected_language = await flight_tools.detect_language(user_input)
                    state["language"] = detected_language if detected_language else "en"
                except Exception as e:
                    logger.error(f"Language detection failed: {e}", exc_info=True)
                    state["language"] = "en"
                logger.info(f"Language set to: {state['language']}")

            language = state["language"]

            # Handle reset - UPDATED with recommendation reset
            if user_input.lower() in ["start over", "reset", "new search"]:
                # Reset session state
                state["memory"] = ConversationBufferMemory(return_messages=True)
                state["main_intent"] = None
                state["sub_intent"] = None
                
                # Reset recommendation opt-out status
                if flight_tools and hasattr(flight_tools, 'reset_session_recommendations'):
                    flight_tools.reset_session_recommendations(session_id)
                
                logger.info(f"Session {session_id} reset including recommendation preferences.")
                await websocket.send_json(
                    {
                        "tool": "session_reset",
                        "agent": "system",
                        "response": "Session reset. How can I help you with your flight search today?",
                    }
                )
                continue

            # Intent classification
            try:
                new_main_intent, new_sub_intent = planner_agent.classify(user_input)
                logger.info(
                    f"New classification: Intent={new_main_intent}, Sub-intent={new_sub_intent}"
                )
            except Exception as e:
                logger.error(f"Error in intent classification: {e}", exc_info=True)
                await websocket.send_json(
                    {
                        "tool": "error",
                        "agent": "system",
                        "response": "Internal error occurred while classifying intent.",
                    }
                )
                continue

            # Maintain continuity
            main_intent, sub_intent = new_main_intent, new_sub_intent
            if (
                stored_main_intent == "flight"
                and stored_sub_intent
                and stored_sub_intent != "unknown"
                and (new_main_intent == "unknown" or new_sub_intent == "unknown")
            ):
                main_intent, sub_intent = stored_main_intent, stored_sub_intent
                logger.info(
                    f"Keeping stored intent for continuity: ({main_intent}, {sub_intent})"
                )
            else:
                state["main_intent"] = main_intent
                state["sub_intent"] = sub_intent
                logger.info(
                    f"Session {session_id} intent updated to ({main_intent}, {sub_intent})"
                )

            # Route by intent
            bot_response = None
            flight_params = None
            try:
                if main_intent == "flight":
                    if sub_intent == "flight_filtering":
                        result = await flight_tools.handle_flight_filtering(
                            user_input, language, memory
                        )
                        bot_response = result.get("response", "")
                        flight_params = result.get("payload", {}).get("flight_params")
                        # Send the filtering result to the client
                        logger.info(f"Sending filtering response: {result}")
                        await websocket.send_json({
                            "tool": result.get("tool", "flight_filter"),
                            "agent": result.get("agent", "flight"),
                            "response": bot_response,
                        })

                    else:  # flight conversation with recommendations - UPDATED with session_id
                        async for partial_result in flight_tools.handle_flight_conversation(
                            user_input, 
                            language, 
                            org_id,      # Pass org_id for recommendations
                            user_id,     # Pass user_id for recommendations
                            profile_id,  # Pass profile_id for recommendations
                            session_id,  # Pass session_id for opt-out tracking
                            memory
                        ):
                            message = {
                                "tool": partial_result.get("tool", "unknown"),
                                "agent": partial_result.get("agent", "unknown"),
                            }
                            if "response" in partial_result and partial_result["response"] is not None:
                                message["response"] = partial_result["response"]
                                bot_response = partial_result["response"]
                            if "payload" in partial_result and partial_result["payload"] is not None:
                                message["payload"] = partial_result["payload"]
                                flight_params = partial_result["payload"].get("flight_params")
                            await websocket.send_json(message)

                    # ✅ Save session after flights with recommendations
                    if bot_response:
                        save_response = await save_session_data(
                            org_id, user_id, profile_id, session_id, user_input, bot_response, flight_params
                        )
                        logger.info(f"Save response: {save_response}")

                else:
                    result = {
                        "tool": "unknown",
                        "agent": "unknown",
                        "response": "Sorry, I can only assist with flight bookings and related queries.",
                    }
                    bot_response = result["response"]
                    await websocket.send_json(result)

                    save_response = await save_session_data(
                        org_id, user_id, profile_id, session_id, user_input, bot_response, None
                    )
                    logger.info(f"Save response: {save_response}")

            except Exception as e:
                logger.error(f"Error while handling flight tools: {e}", exc_info=True)
                await websocket.send_json(
                    {
                        "tool": "error",
                        "agent": "system",
                        "response": "Internal error occurred during request processing.",
                    }
                )
                continue

    except WebSocketDisconnect:
        logger.info(f"Session {session_id} disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        await websocket.send_json(
            {
                "tool": "error",
                "agent": "system",
                "response": "Unexpected error occurred in WebSocket connection.",
            }
        )
    finally:
        if session_id in session_states:
            del session_states[session_id]
            logger.info(f"Session {session_id} cleaned up.")

@app.get("/session/{session_id}/memory")
async def get_session_memory(session_id: str):
    if session_id not in session_states:
        raise HTTPException(status_code=404, detail="Session not found")
    memory = session_states[session_id]["memory"]
    vars = memory.load_memory_variables({})
    return {
        "session_id": session_id,
        "memory_vars": vars,
        "main_intent": session_states[session_id]["main_intent"],
        "sub_intent": session_states[session_id]["sub_intent"],
    }


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    if session_id in session_states:
        # Clear recommendation opt-out status when deleting session
        if "flight_tools" in session_states[session_id]:
            flight_tools = session_states[session_id]["flight_tools"]
            if hasattr(flight_tools, 'reset_session_recommendations'):
                flight_tools.reset_session_recommendations(session_id)
        
        del session_states[session_id]
        logger.info(f"Session {session_id} cleared successfully")
        return {"message": f"Session {session_id} cleared successfully"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "FlightBot is running"}

@app.get("/")
async def root():
    return {"status": "healthy", "message": "FlightBot root"}

if __name__ == "__main__":
    import uvicorn
    print("key:", os.getenv("GOOGLE_API_KEY"))
    logger.info("Starting FlightBot at http://0.0.0.0:8080")
    uvicorn.run(app, host="0.0.0.0", port=8080)