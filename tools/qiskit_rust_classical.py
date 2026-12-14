"""Lower Qiskit clbit/register expressions and identify loop-local parameters."""

from operator import index as integer_index


def _bit_indices(circuit, bits, operand):
    from qiskit.circuit import ClassicalRegister, Clbit

    if isinstance(operand, Clbit):
        operand = (operand,)
    elif not isinstance(operand, ClassicalRegister):
        raise ValueError("classical conditions support measured clbits and registers")
    return [bits[circuit.find_bit(bit).index] for bit in operand]


def _width(kind):
    from qiskit.circuit.classical import types

    if isinstance(kind, types.Bool):
        return 1
    if isinstance(kind, types.Uint) and 1 <= kind.width <= 64:
        return kind.width
    raise ValueError("classical arithmetic supports booleans and unsigned integers up to 64 bits")


def lower_expression(circuit, bits, expression):
    from qiskit.circuit.classical import expr, types

    def lower(node):
        return lower_expression(circuit, bits, node)

    if isinstance(expression, tuple):
        operand, expected = expression
        indices = _bit_indices(circuit, bits, operand)
        value = integer_index(expected)
        if not indices or not 0 <= value < 1 << len(indices):
            raise ValueError("if_else value must fit the classical bit or register")
        return {"kind": "matches", "bits": indices,
                "values": [bool(value >> i & 1) for i in range(len(indices))]}
    width = _width(expression.type)
    if isinstance(expression, expr.Value):
        return {"kind": "literal", "value": int(integer_index(expression.value))}
    if isinstance(expression, expr.Var):
        return {"kind": "bits", "bits": _bit_indices(circuit, bits, expression.var)}
    if isinstance(expression, expr.Cast):
        return {"kind": "cast", "width": width, "operand": lower(expression.operand),
                "boolean": isinstance(expression.type, types.Bool)}
    if isinstance(expression, expr.Unary):
        return {"kind": "unary", "width": width, "operator": expression.op.name.lower(),
                "operand": lower(expression.operand)}
    if isinstance(expression, expr.Binary):
        return {"kind": "binary", "width": width, "operator": expression.op.name.lower(),
                "left": lower(expression.left), "right": lower(expression.right)}
    if isinstance(expression, expr.Index):
        return {"kind": "index", "width": _width(expression.target.type),
                "target": lower(expression.target), "index": lower(expression.index)}
    raise ValueError(f"unsupported classical expression {type(expression).__name__}")


def lower_switch(circuit, bits, operation, lower_block):
    """Represent mutually exclusive cases with the worker's conditional branches."""
    from qiskit.circuit import CASE_DEFAULT
    from qiskit.circuit.classical import expr

    target = operation.target
    if isinstance(target, expr.Var):
        target = target.var

    def equal(value):
        if not isinstance(target, expr.Expr):
            return lower_expression(circuit, bits, (target, value))
        return {"kind": "binary", "operator": "equal", "width": 1,
                "left": lower_expression(circuit, bits, target),
                "right": {"kind": "literal", "value": int(value)}}

    def either(conditions):
        if len(conditions) == 1:
            return conditions[0]
        middle = len(conditions) // 2
        return {"kind": "binary", "operator": "logic_or", "width": 1,
                "left": either(conditions[:middle]), "right": either(conditions[middle:])}

    def branch(condition, yes, no):
        return ([{"op": "if_expr", "condition": condition,
                  "then_instructions": yes[0], "then_phase": yes[1],
                  "else_instructions": no[0], "else_phase": no[1]}], 0.0)

    def choose(cases, otherwise):
        if not cases:
            return otherwise
        if len(cases) == 1:
            condition, body = cases[0]
            return body if otherwise is None else branch(condition, body, otherwise)
        # Every case on the left is chosen only after its membership test passes.
        # Split by case blocks to keep grouped labels from duplicating the body.
        middle = len(cases) // 2
        left, right = cases[:middle], cases[middle:]
        return branch(either([condition for condition, _ in left]),
                      choose(left, None), choose(right, otherwise))

    cases, otherwise = [], ([], 0.0)
    for labels, block in operation.cases_specifier():
        body = lower_block(block)
        if CASE_DEFAULT in labels:
            otherwise = body
        elif labels:
            cases.append((either([equal(value) for value in labels]), body))
    return choose(cases, otherwise)


def loop_parameters(circuit):
    """The bound index parameter of a Qiskit for-loop is local to its body."""
    from qiskit.circuit import ControlFlowOp, ForLoopOp

    local = set()
    for item in circuit.data:
        operation = item.operation
        if isinstance(operation, ForLoopOp) and operation.params[1] is not None:
            local.add(operation.params[1])
        if isinstance(operation, ControlFlowOp):
            for block in operation.blocks:
                local.update(loop_parameters(block))
    return local
