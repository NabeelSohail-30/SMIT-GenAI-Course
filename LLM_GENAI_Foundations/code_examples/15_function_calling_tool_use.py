"""
15 - Function calling (tool use): the full five-step loop.

WHAT THIS DEMONSTRATES
    The model does NOT execute anything. It returns a structured REQUEST to
    call a function; your code decides whether to run it, runs it, and sends
    the result back. The script prints each of the five steps so the boundary
    between "model decides" and "your code executes" is impossible to miss.

    Uses OpenAI's SDK. Anthropic and Gemini have equivalent features with
    different syntax - the loop is the same everywhere.

    This loop, repeated until the model stops asking for tools, is essentially
    what an "agent" is. You are building a one-step agent by hand here; the
    LangChain/LangGraph module later in the course automates this exact cycle.

PAIRS WITH
    lectures/14_structured_output_and_function_calling.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 15_function_calling_tool_use.py
"""

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIError

MODEL = "gpt-4o-mini"  # VERIFY BEFORE CLASS

USER_QUESTION = "What's the weather like in Karachi right now? Should I take an umbrella?"


# --- The actual function. Fake data, but a real Python function. -------------
def get_weather(city, unit="celsius"):
    """Pretend weather service. A real one would call an actual API."""
    fake_data = {
        "karachi": {"temp_c": 34, "condition": "Humid, light rain expected", "rain_chance": 70},
        "lahore":  {"temp_c": 39, "condition": "Clear and hot", "rain_chance": 5},
        "murree":  {"temp_c": 18, "condition": "Overcast", "rain_chance": 40},
    }
    record = fake_data.get(city.lower())
    if record is None:
        return {"error": f"No weather data available for {city}"}
    temp = record["temp_c"] if unit == "celsius" else round(record["temp_c"] * 9 / 5 + 32)
    return {"city": city, "temperature": temp, "unit": unit,
            "condition": record["condition"], "rain_chance_percent": record["rain_chance"]}


# --- The description the model reads. Write these like docstrings for a ------
# --- colleague: the model picks tools and fills arguments based ONLY on -------
# --- what you write here. Vague descriptions produce wrong calls. -------------
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city. Use this whenever "
                       "the user asks about weather, temperature or rain.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string",
                         "description": "City name, e.g. 'Karachi'"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"],
                         "description": "Temperature unit. Default celsius."},
            },
            "required": ["city"],
        },
    },
}]

AVAILABLE_FUNCTIONS = {"get_weather": get_weather}


def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("ERROR: OPENAI_API_KEY not found. Copy .env.example to .env "
                 "and add your key. See lectures/07_getting_api_keys.txt")

    client = OpenAI(api_key=api_key)
    messages = [{"role": "user", "content": USER_QUESTION}]

    # ---- STEP 1: send the question ALONG WITH the tool definitions ----------
    print("=" * 72)
    print("STEP 1 - send the question plus the list of available tools")
    print("=" * 72)
    print(f"  user: {USER_QUESTION}")
    print(f"  tools offered: {[t['function']['name'] for t in TOOLS]}")

    try:
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, temperature=0,
        )
    except APIError as exc:
        sys.exit(f"ERROR: The API returned an error: {exc}")

    reply = response.choices[0].message

    # ---- STEP 2: the model asks for a tool call (or just answers) -----------
    print("\n" + "=" * 72)
    print("STEP 2 - the model responds with a TOOL CALL REQUEST")
    print("=" * 72)

    if not reply.tool_calls:
        print("  The model answered directly without using a tool:")
        print(f"  {reply.content}")
        print("\n  That is a valid outcome - tools are optional. Try a question")
        print("  that genuinely needs one.")
        return

    for call in reply.tool_calls:
        print(f"  function name : {call.function.name}")
        print(f"  arguments     : {call.function.arguments}")
    print("\n  Note this is STRUCTURED DATA in a dedicated field, not text we")
    print("  had to parse out of a sentence. That is why tool use is more")
    print("  reliable than asking for JSON (script 14).")
    print("  Note also: NOTHING HAS BEEN EXECUTED YET.")

    # The assistant's tool-call message must go into the history before we
    # append any results, or the next request will be rejected as malformed.
    messages.append(reply)

    # ---- STEP 3: OUR CODE executes the function -----------------------------
    print("\n" + "=" * 72)
    print("STEP 3 - OUR CODE validates and runs the function")
    print("=" * 72)

    for call in reply.tool_calls:
        function = AVAILABLE_FUNCTIONS.get(call.function.name)
        if function is None:
            # The model asked for something we do not offer. Never blindly
            # dispatch on a name the model produced.
            result = {"error": f"Unknown function {call.function.name}"}
        else:
            try:
                args = json.loads(call.function.arguments)
                print(f"  calling {call.function.name}(**{args})")
                result = function(**args)
            except (json.JSONDecodeError, TypeError) as exc:
                result = {"error": f"Bad arguments: {exc}"}

        print(f"  returned: {result}")

        # ---- STEP 4: send the result back, linked by tool_call_id -----------
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,   # links this result to that request
            "content": json.dumps(result),
        })

    print("\n" + "=" * 72)
    print("STEP 4 - send the function's result back to the model")
    print("=" * 72)
    print(f"  the message list now has {len(messages)} entries:")
    for i, msg in enumerate(messages, 1):
        role = msg["role"] if isinstance(msg, dict) else msg.role
        print(f"    {i}. role={role}")

    # ---- STEP 5: the model writes its final answer using that result --------
    try:
        final = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, temperature=0,
        )
    except APIError as exc:
        sys.exit(f"ERROR: The API returned an error: {exc}")

    print("\n" + "=" * 72)
    print("STEP 5 - the model's final answer, written using our data")
    print("=" * 72)
    print(f"  {final.choices[0].message.content}")

    print("\n" + "=" * 72)
    print("THE POINT")
    print("=" * 72)
    print("  The model never touched a weather service. It has no internet, no")
    print("  clock, no database (lectures/17). It decided WHICH function to")
    print("  call and WITH WHAT ARGUMENTS - our code did everything else.")
    print()
    print("  All execution and all authorisation stayed on our side. That")
    print("  boundary is the whole security model for agents.")
    print()
    print("  Try this: change get_weather to return a temperature of 200 and")
    print("  re-run. The model faithfully reports 200 degrees, because our")
    print("  function is its only source of truth.")


if __name__ == "__main__":
    main()
