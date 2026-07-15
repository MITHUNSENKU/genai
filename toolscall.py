import os
import json
from groq import Groq
from dotenv import load_dotenv
from tavily import TavilyClient

# Load environment variables
load_dotenv()

# Set up Tavily API Key (handling Google Colab env safely)
try:
    from google.colab import userdata
    tavily_key = userdata.get("TAVILY_API_KEY")
    if tavily_key:
        os.environ["TAVILY_API_KEY"] = tavily_key
except ImportError:
    pass

tavily_api_key = os.getenv("TAVILY_API_KEY")
tavily = TavilyClient(api_key=tavily_api_key) if tavily_api_key else None

# 1. Initialize Client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 2. Define Tool Schema
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Tokyo'"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current or factual information. "
                           "Use for recent events, live data, or anything you're unsure about.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"],
            },
        },
    }
]

# 3. Define the Actual Function Logic
def get_weather(city):
    # Replace this with a real API call (e.g., OpenWeatherMap)
    return f"The weather in {city} is sunny with a temperature of 22°C."

def web_search(query):
    """Search the web and return the top results as text."""
    if not tavily:
        return "Error: TAVILY_API_KEY environment variable is not configured."
    try:
        results = tavily.search(query, max_results=3)
        snippets = []
        for r in results.get("results", []):
            snippets.append(f"- {r['title']}: {r['content'][:200]}")
        return "\n".join(snippets) if snippets else "No results found."
    except Exception as e:
        return f"Error executing Tavily search: {str(e)}"

# Direct test call for web_search as requested
print("--- Direct Test: web_search('hi') ---")
print(web_search("hi"))
print("------------------------------------\n")

# 4. Initial Conversation
messages = [
    {"role": "user", "content": "What are the latest developments in AI regulation?"}
]

# 5. First API Call (Model decides to use tool)
response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=messages,
    tools=tools,
    tool_choice="auto",
)

message = response.choices[0].message

# 6. Check for Tool Calls
if message.tool_calls:
    # Add the assistant's message (containing the tool call) to history
    messages.append(message)
    
    # Execute the functions for each tool call
    for tool_call in message.tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)
        
        print(f"Calling function: {function_name} with args: {function_args}")
        
        # Map function name to actual python function
        if function_name == "get_weather":
            function_response = get_weather(city=function_args.get("city"))
        elif function_name == "web_search":
            function_response = web_search(query=function_args.get("query"))
        else:
            function_response = "Error: Unknown function"

        # 7. Send Result Back to Model
        messages.append({
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": function_name,
            "content": function_response,
        })

    # 8. Second API Call (Model generates final answer)
    second_response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages
    )
    
    print("Final Answer:", second_response.choices[0].message.content)

else:
    print("Direct answer:", message.content)
   