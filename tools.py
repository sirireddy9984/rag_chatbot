"""Tools the chatbot can choose to use. For now there is one: a calculator."""
import ast
import operator

# The only math operations the calculator allows.
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node):
    """Work out one piece of the expression, then combine the pieces."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("Only numbers and + - * / ( ) are allowed")


def calculator(expression: str) -> str:
    """Safely calculate a math expression.

    We do not use Python's eval(), because eval() would run any code the
    model sends. Here, anything that is not simple math is rejected.
    """
    try:
        if len(expression) > 200:
            raise ValueError("Expression is too long")
        tree = ast.parse(expression.strip(), mode="eval")
        return str(round(_evaluate(tree.body), 10))
    except ZeroDivisionError:
        return "Error: cannot divide by zero"
    except (ValueError, SyntaxError, TypeError, OverflowError, RecursionError) as e:
        return f"Error: {e}"


# This description is sent to the model so it knows the tool exists.
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Do exact math on two or more numbers. Never use it for names, words or facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Numbers and + - * / ( ) only, for example (120 + 80) * 3",
                    }
                },
                "required": ["expression"],
            },
        },
    }
]

TOOL_FUNCTIONS = {"calculator": calculator}


def run_tool(name: str, arguments: dict) -> str:
    """Run the tool the model asked for. Errors go back to the model as text."""
    if name not in TOOL_FUNCTIONS:
        return f"Error: unknown tool '{name}'"
    try:
        return TOOL_FUNCTIONS[name](**arguments)
    except (TypeError, AttributeError) as e:
        return f"Error: {e}"
