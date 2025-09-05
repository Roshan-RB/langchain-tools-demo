# 🧰 LangChain Tools — 3 Ways

This Streamlit app demonstrates **three different ways** to create and use tools in [LangChain](https://www.langchain.com/).  
It’s a hands-on mini-lab where you can play with real tools and peek at their source code.

---

## Screenshots
<img width="1012" height="824" alt="image" src="https://github.com/user-attachments/assets/c1542df5-db5b-481e-9d93-e75ce7b8f5f3" />
<div style="max-height: 300px; overflow-y: auto;">

```python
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

 ```
</div>



<img width="984" height="434" alt="image" src="https://github.com/user-attachments/assets/f0df339b-ffee-4350-824a-754a8e5c819e" />

<div style="max-height: 300px; overflow-y: auto;">

```python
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
    name='temperature_converter',
    description='Convert a temperature between Celsius (C), Fahrenheit (F), and Kelvin (K).',
    args_schema=TempInput,
    return_direct=False,
)

 ```
</div>

<img width="974" height="792" alt="image" src="https://github.com/user-attachments/assets/26ccb1cf-b75e-4851-b142-74bd8238ed89" />
<div style="max-height: 300px; overflow-y: auto;">

```python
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
```
</div>

- BMI Calculator (`@tool`)
- Temperature Converter (`StructuredTool`)
- Keyword Extractor (`BaseTool`)

---

## 🚀 Features
- **Interactive UI** with [Streamlit](https://streamlit.io/)
- **Three tool patterns** side by side:
  1. `@tool` decorator → quick wrapper around a function  
  2. `StructuredTool` + Pydantic → schema-validated tool  
  3. `BaseTool` subclass → fully custom tool  
- **Expandable code sections** to view the exact implementation
- **Version-tolerant imports** for compatibility across LangChain releases
- Runs **entirely offline** — no API keys or LLMs required

---

## 🛠️ Installation

Clone the repo:

```bash
git clone https://github.com/<your-username>/langchain-tools-demo.git
cd langchain-tools-demo
