*This project has been created as part of the 42 curriculum by kri-.*

# Call Me Maybe

## Description

Call Me Maybe turns a natural-language request into a JSON function call.
For example, given “What is the sum of 2 and 3?”, the program selects
`fn_add_numbers` and supplies `2.0` and `3.0` as its arguments. It records
the proposed call without executing the function.

The project explores how to get structured output from a small language
model. Qwen3-0.6B selects a function from a supplied list. Python uses that
function's schema to determine the argument names, types and JSON structure.

## Instructions

### Installation

Use Python 3.10 or later, [uv](https://docs.astral.sh/uv/) and GNU Make.
Run commands from the repository root with the supplied `llm_sdk/` directory
in place. The first run needs internet access to download the model unless
it is already cached.

```sh
make install
```

This runs `uv sync`. The Makefile stores the environment, caches and temporary
files under `$HOME/goinfre/$USER`. If that location is unavailable, use a
writable directory dedicated to this project. Pass the same override to
each Make command.

```sh
make install GOINFRE="$HOME/.cache/callme"
make run GOINFRE="$HOME/.cache/callme"
```

**Warning** — `make clean` recursively deletes the entire `GOINFRE` directory,
including any unrelated files there. Check its value before using this target.

### Input files

Both inputs must be non-empty JSON arrays. If the data files are missing
from a fresh checkout, create `data/input/` and save the following examples
under the indicated paths for a one-prompt run.

**`data/input/functions_definition.json`** defines the available functions.
Each name must be unique. Every parameter listed is required.

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {
      "a": {"type": "number"},
      "b": {"type": "number"}
    },
    "returns": {"type": "number"}
  }
]
```

**`data/input/function_calling_tests.json`** contains one request per object.

```json
[
  {"prompt": "What is the sum of 2 and 3?"}
]
```

### Example usage

Run with the default paths, or set the OpenMP thread count explicitly.
The `run` target defaults to four threads if `OMP_NUM_THREADS` is unset.

```sh
make run
make run OMP_NUM_THREADS=4
```

Use `ARGS` to override any combination of paths. This example writes to a
separate output file so the default results are preserved.

```sh
make run ARGS="--functions_definition data/input/functions_definition.json --input data/input/function_calling_tests.json --output data/output/example.json"
```

The direct entry point is `uv run python -m src`. It accepts the same flags.
Use `uv run python -m src --help` to list them. Direct invocation uses the
environment and cache settings of the current shell.

### Output

By default, the program writes `data/output/function_calling_results.json`.
It creates missing parent directories and replaces the file on each run.
The example inputs produce the following array.

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  }
]
```

## Algorithm

1. **Validate the inputs.** [The loader](src/load_store.py) checks the JSON
   arrays against [Pydantic models](src/models.py) and rejects duplicate
   function names. The program loads the model and builds a mapping from
   token IDs to decoded text once per run.
2. **Build the context.** [The context builder](src/builder.py) places each
   function's name, description and parameters in the system message. It adds
   the request as the user message and starts the assistant response with
   `{"name": "` so the next token belongs to the function name.
3. **Select the function using constrained decoding.** Constrained decoding
   limits which tokens (pieces of text) the model can choose at each step.
   [The generator](src/generator.py) tokenizes each available function name
   together with its closing quote. As the name takes shape, it allows only
   tokens that continue a name still in the running.

   For example, suppose the available functions are `fn_add_numbers` and
   `fn_greet`. The generator appends any shared tokens without calling the
   model. Where the names diverge, it asks the model for logits (next-token
   scores). `pick_best_token()` selects the highest-scoring allowed token,
   even if a token from outside that set scores higher. Once only one name
   remains, the generator appends the rest of it. This guarantees that the
   selected function exists, though it may still be wrong for the request.
4. **Fill the arguments.** `get_parameters()` visits the schema in declaration
   order. It supplies each key and separator, obtains a value using the rules
   below, then adds the completed argument to the model context. Later values
   can therefore depend on earlier arguments.
5. **Serialize the result.** Python assembles the prompt, selected name and
   typed arguments into a result object. The JSON writer handles punctuation
   and escaping, including quotes and backslashes in regular expressions.

### How values are obtained

| Schema type | Extraction and decoding |
| --- | --- |
| `number` | Convert to a finite Python float, so an input of `16` becomes `16.0`. |
| `integer` | Convert to a Python integer. Decimal points are excluded during generation. |
| `boolean` | Compare the model scores for the tokens representing `true` and `false`. |
| `string` | Copy an identifiable quoted value or generate text until an unescaped closing quote or the 128-token limit. |

When all parameters are numeric and the count of numeric literals matches
the schema, the generator assigns them in prompt order. Otherwise it decodes
up to 32 tokens per number. It permits digits, an initial minus sign, one
decimal point after a digit for floats, and a comma or closing brace after
a digit to end the value.

A single quoted literal maps directly to a single string argument. For
substitutions, the words `in`, `with` and `word` help identify the source,
replacement and whole-word pattern. For example, “the word 'cat'” produces
the regex `\bcat\b`, which leaves “catalog” unchanged.

## Design decisions

- **Keep function selection within the supplied list.** Including the closing
  quote distinguishes a complete name such as `fn_add` from a longer name
  such as `fn_add_numbers`.
- **Reuse known values.** Copying quoted text preserves capitalization and
  whitespace. Skipping predictable tokens also saves model calls because
  the SDK processes the input context on each call.
- **Separate structure from meaning.** The schema determines which keys
  appear. The model can still infer values that are implicit in a request,
  such as the pattern for vowels or the symbol meant by “asterisks”.

## Performance analysis

A timed run with a cached Qwen3-0.6B model, four OpenMP threads, six function
definitions and 11 prompts finished in about 1 minute 45 seconds, below the five-minute
target. This measurement excludes dependency installation and the initial
model download. Hardware, context length and generated string length affect
runtime.

All 11 results selected the expected function and passed the argument checks.
This small sample covers addition, greetings, string reversal, square roots
and regex substitutions. It does not establish accuracy on unseen requests.
For example, numeric arguments mentioned in a different order from the schema
can be assigned to the wrong keys.

If a prompt fails during generation, the program reports the error on standard
error and continues. Check the result count as well as JSON validity because
a failed prompt can leave the output array shorter than the input.

## Testing strategy

Run the following checks from the repository root.

```sh
make lint
make lint-strict
time make run
python3 -m json.tool data/output/function_calling_results.json
```

The lint targets run Flake8 and mypy. Both passed during validation.
`json.tool` checks JSON syntax. To verify the contents, the 11-prompt test
also used these checks.

1. Compare the output count and prompt order with the input.
2. Check the selected function, exact parameter keys and value types against
   the definitions. Check that whole numbers in `number` fields are floats.
3. Compare names and quoted strings with their original spelling and case.
4. Apply each generated pattern and replacement to its source with
   `re.sub`. Compare the resulting text with the requested transformation.
   For example, replacing vowels in `Programming is fun` with asterisks must
   produce `Pr*gr*mm*ng *s f*n`.

For step-by-step inspection, `make debug` starts the Python debugger.
It accepts the same `ARGS` overrides as `make run`.

## Resources

- [How LLMs work](https://youtu.be/nYiP5mZC1Zw?si=GAyNAEiB74nhEiu2)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [The 4 Things Qwen-3’s Chat Template Teaches Us](https://huggingface.co/blog/qwen-3-chat-template-deep-dive)
- [ChatML and chat templates in the Hugging Face course](https://huggingface.co/learn/llm-course/chapter11/2)
- [Chat template walkthrough](https://zayunsna.github.io/tips/2026-10-27-chat_template/)
- [Python JSON encoding and decoding](https://docs.python.org/3/library/json.html)
- [Python regular expressions](https://docs.python.org/3/library/re.html)

## Challenges
- **Understanding the subject** At first, I found it difficult to see howtokens, logits and function calling fit together. I followed a simpleaddition prompt from the input file to the expected JSON output. Thishelped me understand when the model makes a choice and when Python canfill in details from the function definition.
- **Identifying the decoding constraints** I had to decide which tokenswere valid at each step. For function names, I kept only tokens thatcould continue an available name. For numbers, I allowed a minus signonly at the beginning and a decimal point only once, after a digit.
- **Writing regular expressions**. Extracting quoted text became trickywhen a sentence contained several quoted strings or an apostrophe in aword like I'm. I used capturing groups to match opening and closingquotes and checked the surrounding characters to recognize apostrophes.
- **Keeping the run under five minutes** Asking the model to predict everytoken took time. I skipped model calls when only one token was possibleand reused values I could extract directly from the prompt.
### AI usage

Claude chat AI was used to understand the subject and terminologies like hugging face, 
tensor, vocabulary, tokenization and BPE. It was also used to plan the work flow 
of the project, fix implementation errors and optimize code.

OpenAI Codex helped implement parameter extraction and optimize function
selection in `src/generator.py`, and configure the Makefile's thread default.
It also helped restore the addition definition, time the 11-prompt run,
check output values and types, run static checks and write this README.
