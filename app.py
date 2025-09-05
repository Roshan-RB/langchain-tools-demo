import streamlit as st
import inspect

# Try to import from the modern locations first, then fall back for older LangChain versions.
try:
    from langchain_core.tools import tool, BaseTool, StructuredTool
except Exception:
    from langchain.tools import tool, StructuredTool  # type: ignore
    try:
        from langchain_core.tools import BaseTool  # type: ignore
    except Exception:
        from langchain.tools.base import BaseTool  # type: ignore

from typing import Type, Literal, List, Tuple
from pydantic import BaseModel, Field
import re
from collections import Counter

st.set_page_config(page_title="LangChain Tools", page_icon="🧰")

st.title("🧰 LangChain Tools — 3 Ways")
st.markdown("""
    This mini app demonstrates **three different ways** to create tools in LangChain:
    - **@tool** decorator
    - **StructuredTool** with Pydantic schemas
    - subclassing **BaseTool**
    """
)

with st.sidebar:
    st.header("What is this?")
    st.markdown(
        "- A tiny lab to learn **three ways** to build LangChain tools:\n"
        "  1. `@tool` → label a function\n"
        "  2. `StructuredTool` → function + schema\n"
        "  3. `BaseTool` → full custom class\n"
    )
    st.divider()
    st.subheader("How to use")
    st.markdown(
        "1. Open each tab\n"
        "2. Enter values\n"
        "3. Click the button\n"
        "4. Expand **Show code** to see the pattern"
    )
    st.divider()
    st.subheader("Why three ways?")
    st.markdown(
        "- **Fast:** `@tool`\n"
        "- **Safe/typed:** `StructuredTool`\n"
        "- **Flexible:** `BaseTool`"
    )
    st.info("Tip: Tools here run locally—no LLM needed. You can wire them into an agent later.")


# -----------------------------
# 1) @tool decorator — BMI
# -----------------------------

@tool
def bmi(weight_kg: float, height_cm: float) -> float:
    """Compute Body Mass Index given `weight_kg` and `height_cm`.
    BMI = weight_kg / (height_m^2)
    Returns the BMI as a float rounded to 2 decimals.
    """
    if height_cm <= 0:
        raise ValueError("height_cm must be > 0")
    if weight_kg <= 0:
        raise ValueError("weight_kg must be > 0")
    height_m = height_cm / 100.0
    bmi_value = weight_kg / (height_m ** 2)
    return round(bmi_value, 2)

def bmi_category(value: float) -> str:
    if value < 18.5:
        return "Underweight"
    elif value < 25:
        return "Normal weight"
    elif value < 30:
        return "Overweight"
    else:
        return "Obesity"

# ---------------------------------------------
# 2) StructuredTool + Pydantic — Temperature
# ---------------------------------------------

class TempInput(BaseModel):
    value: float = Field(description="Temperature numeric value")
    from_unit: Literal["C", "F", "K"] = Field(description="Source unit")
    to_unit: Literal["C", "F", "K"] = Field(description="Target unit")

def convert_temp(value: float, from_unit: str, to_unit: str) -> float:
    # Normalize
    u_from = from_unit.upper()
    u_to = to_unit.upper()

    # Convert from source to Kelvin
    if u_from == "C":
        kelvin = value + 273.15
    elif u_from == "F":
        kelvin = (value - 32) * 5/9 + 273.15
    elif u_from == "K":
        kelvin = value
    else:
        raise ValueError("Unsupported from_unit")

    # Kelvin to target
    if u_to == "C":
        out = kelvin - 273.15
    elif u_to == "F":
        out = (kelvin - 273.15) * 9/5 + 32
    elif u_to == "K":
        out = kelvin
    else:
        raise ValueError("Unsupported to_unit")

    return round(out, 2)

TemperatureConverter = StructuredTool.from_function(
    func=convert_temp,
    name="temperature_converter",
    description="Convert a temperature between Celsius (C), Fahrenheit (F), and Kelvin (K).",
    args_schema=TempInput,
    return_direct=False,
)

# ---------------------------------------------
# 3) BaseTool subclass — Keyword Extractor
# ---------------------------------------------

class KeywordInput(BaseModel):
    text: str = Field(description="Input text to extract keywords from")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of keywords to return (1-20)")

def _simple_keywords(text: str, top_k: int) -> List[Tuple[str, int]]:
    # Basic cleanup
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", text.lower())
    tokens = [t for t in cleaned.split() if len(t) > 2]

    # Stop words (tiny list for demo)
    stop = set(
        ("a an the and or but if then else on in at to for from of with into by is are was were be been being "
         "this that those these there here where when who whom whose why how what which about above below under over "
         "very really just much many more most less least can could should would might may will shall do does did "
         "not nor than as it's its i'm you're we're they're he'll she'll won't can't don't isn't aren't wasn't weren't").split()
    )

    filtered = [t for t in tokens if t not in stop]
    counts = Counter(filtered)
    return counts.most_common(top_k)

class KeywordTool(BaseTool):
    name: str = "keyword_extractor"
    description: str = "Extract simple keywords by frequency from a block of text."
    args_schema: Type[BaseModel] = KeywordInput

    def _run(self, text: str, top_k: int = 5):
        return _simple_keywords(text, top_k)

    async def _arun(self, text: str, top_k: int = 5):
        # Async path not needed for demo
        return _simple_keywords(text, top_k)

# ----------------------
# Streamlit UI
# ----------------------
tab1, tab2, tab3 = st.tabs(["1) @tool — BMI", "2) StructuredTool — Temperature", "3) BaseTool — Keywords"])

with tab1:
    st.subheader("`@tool` Decorator — BMI Calculator")
    w = st.number_input("Weight (kg)", min_value=1.0, value=70.0, step=0.5)
    h = st.number_input("Height (cm)", min_value=50.0, value=175.0, step=0.5)
    if st.button("Compute BMI", key="bmi_btn"):
        try:
            # ✅ Use .invoke with a dict for Tool calls
            val = bmi.invoke({"weight_kg": w, "height_cm": h})
            st.success(f"BMI: **{val}** ({bmi_category(val)})")
        except Exception as e:
            st.error(str(e))

    with st.expander("Show code", expanded=True):
        try:
            # bmi here is a Tool; try to get the original function body if available
            src = inspect.getsource(bmi.func if hasattr(bmi, "func") else bmi)
        except Exception:
            src = "@tool\ndef bmi(weight_kg: float, height_cm: float) -> float:\n    ...\n"
        st.code(src, language="python")

with tab2:
    st.subheader("`StructuredTool` + Pydantic — Temperature Converter")
    colA, colB, colC = st.columns(3)
    with colA:
        val = st.number_input("Value", value=37.0)
    with colB:
        from_u = st.selectbox("From", ["C", "F", "K"], index=0)
    with colC:
        to_u = st.selectbox("To", ["C", "F", "K"], index=1)

    if st.button("Convert", key="temp_btn"):
        try:
            # ✅ Use .invoke with a dict
            result = TemperatureConverter.invoke({"value": val, "from_unit": from_u, "to_unit": to_u})
            st.success(f"Converted: **{result} {to_u}**")
        except Exception as e:
            st.error(str(e))

    with st.expander("Show code", expanded=True):
        try:
            src_schema = inspect.getsource(TempInput)
            src_func = inspect.getsource(convert_temp)
        except Exception:
            src_schema = "class TempInput(BaseModel):\n    value: float\n    from_unit: Literal['C','F','K']\n    to_unit: Literal['C','F','K']\n"
            src_func = "def convert_temp(value: float, from_unit: str, to_unit: str) -> float:\n    ...\n"
        src_tool = (
            "TemperatureConverter = StructuredTool.from_function(\n"
            "    func=convert_temp,\n"
            "    name='temperature_converter',\n"
            "    description='Convert a temperature between Celsius (C), Fahrenheit (F), and Kelvin (K).',\n"
            "    args_schema=TempInput,\n"
            "    return_direct=False,\n"
            ")"
        )
        st.code(src_schema + "\n" + src_func + "\n" + src_tool, language="python")

with tab3:
    st.subheader("Subclass `BaseTool` — Keyword Extractor")
    txt = st.text_area(
        "Paste some text",
        value="LangChain makes it easier to build LLM-powered applications by composing tools, prompts, and chains. Tools can be built in multiple ways."
    )
    k = st.slider("Top K keywords", min_value=1, max_value=20, value=5)
    if st.button("Extract", key="kw_btn"):
        try:
            # ✅ Use .invoke with a dict
            pairs = KeywordTool().invoke({"text": txt, "top_k": k})
            if not pairs:
                st.warning("No keywords found.")
            else:
                st.write("**Keywords (term, count):**")
                st.table(pairs)
        except Exception as e:
            st.error(str(e))

    with st.expander("Show code", expanded=True):
        try:
            src_input = inspect.getsource(KeywordInput)
            src_impl = inspect.getsource(_simple_keywords)
            src_tool = inspect.getsource(KeywordTool)
            st.code(src_input + "\n" + src_impl + "\n" + src_tool, language="python")
        except Exception:
            st.code(
                "class KeywordInput(BaseModel):\n"
                "    text: str\n"
                "    top_k: int = 5\n\n"
                "class KeywordTool(BaseTool):\n"
                "    name = 'keyword_extractor'\n"
                "    args_schema = KeywordInput\n"
                "    def _run(self, text: str, top_k: int = 5):\n"
                "        ...\n",
                language="python",
            )

st.caption("Tip: You can import these tools into an agent or chain later. This app focuses on **how to create** tools.")
