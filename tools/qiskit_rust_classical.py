"""Lower Qiskit clbit/register expressions and identify loop-local parameters."""

from operator import index as integer_index


def _bit_indices(circuit, bits, operand, variables=None):
    from qiskit.circuit import ClassicalRegister, Clbit

    if isinstance(operand, Clbit):
        operand = (operand,)
    elif not isinstance(operand, ClassicalRegister):
        if variables is not None and operand in variables:
            return variables[operand]
        raise ValueError("classical variable has no local storage")
    return [bits[circuit.find_bit(bit).index] for bit in operand]


def _width(kind):
    from qiskit.circuit.classical import types

    if isinstance(kind, types.Bool):
        return 1
    if isinstance(kind, types.Uint) and 1 <= kind.width <= 64:
        return kind.width
    raise ValueError("classical arithmetic supports booleans and unsigned integers up to 64 bits")


def _wide_uint(kind):
    from qiskit.circuit.classical import types

    return isinstance(kind, types.Uint) and kind.width > 64


def _matches(indices, expected):
    try:
        value = integer_index(expected)
    except TypeError as exc:
        raise ValueError("classical register comparison needs an exact integer literal") from exc
    if not indices or not 0 <= value < 1 << len(indices):
        raise ValueError("classical comparison value must fit the bit or register")
    return {"kind": "matches", "bits": indices,
            "values": [bool(value >> i & 1) for i in range(len(indices))]}


def _register_bits(circuit, bits, node, variables):
    from qiskit.circuit.classical import expr, types

    # Equality and truthiness are unchanged by an unsigned widening cast.
    while (isinstance(node, expr.Cast) and isinstance(node.type, types.Uint)
           and isinstance(node.operand.type, types.Uint)
           and node.type.width >= node.operand.type.width):
        node = node.operand
    if not isinstance(node, expr.Var):
        raise ValueError("wide classical operands must be registers or exact integer literals")
    return _bit_indices(circuit, bits, node.var, variables)


def _logic_not(operand):
    return {"kind": "unary", "operator": "logic_not", "width": 1, "operand": operand}


def lower_expression(circuit, bits, expression, variables=None):
    from qiskit.circuit.classical import expr, types

    def lower(node):
        return lower_expression(circuit, bits, node, variables)

    if isinstance(expression, tuple):
        operand, expected = expression
        return _matches(_bit_indices(circuit, bits, operand, variables), expected)

    if (isinstance(expression, expr.Cast) and isinstance(expression.type, types.Bool)
            and _wide_uint(expression.operand.type)):
        indices = _register_bits(circuit, bits, expression.operand, variables)
        return _logic_not(_matches(indices, 0))
    if (isinstance(expression, expr.Index) and isinstance(expression.target, expr.Var)
            and _wide_uint(expression.target.type)):
        return {"kind": "index_bits",
                "bits": _register_bits(circuit, bits, expression.target, variables),
                "index": lower(expression.index)}
    if (isinstance(expression, expr.Binary)
            and expression.op in (expr.Binary.Op.EQUAL, expr.Binary.Op.NOT_EQUAL)
            and (_wide_uint(expression.left.type) or _wide_uint(expression.right.type))):
        left, right = expression.left, expression.right
        if isinstance(left, expr.Value):
            left, right = right, left
        left_bits = _register_bits(circuit, bits, left, variables)
        if isinstance(right, expr.Value):
            value = right.value
            # The common promoted type can hold values the narrower register never can.
            condition = ({"kind": "literal", "value": 0}
                         if isinstance(value, int) and value >= 1 << len(left_bits)
                         else _matches(left_bits, value))
        else:
            condition = {"kind": "equal_bits", "left": left_bits,
                         "right": _register_bits(circuit, bits, right, variables)}
        return _logic_not(condition) if expression.op == expr.Binary.Op.NOT_EQUAL else condition

    width = _width(expression.type)
    if isinstance(expression, expr.Value):
        return {"kind": "literal", "value": int(integer_index(expression.value))}
    if isinstance(expression, expr.Var):
        return {"kind": "bits", "bits": _bit_indices(circuit, bits, expression.var, variables)}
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


def lower_switch(circuit, bits, operation, lower_block, variables=None):
    """Represent mutually exclusive cases with the worker's conditional branches."""
    from qiskit.circuit import CASE_DEFAULT
    from qiskit.circuit.classical import expr

    target = operation.target
    def equal(value):
        if not isinstance(target, expr.Expr):
            return lower_expression(circuit, bits, (target, value), variables)
        return {"kind": "binary", "operator": "equal", "width": 1,
                "left": lower_expression(circuit, bits, target, variables),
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


def allocate_variables(circuit, variables, start):
    for variable in circuit.iter_declared_vars():
        if variable.var not in variables:
            stop = start + _width(variable.type)
            variables[variable.var] = list(range(start, stop))
            start = stop
    return start


def lower_store(circuit, bits, operation, variables):
    from qiskit.circuit.classical import expr

    target = operation.lvalue
    index = None
    if isinstance(target, expr.Index):
        index = lower_expression(circuit, bits, target.index, variables)
        target = target.target
    if not isinstance(target, expr.Var):
        raise ValueError("store needs a variable, register, or indexed bit")
    result = {
        "op": "store", "bits": _bit_indices(circuit, bits, target.var, variables),
        "value": lower_expression(circuit, bits, operation.rvalue, variables),
    }
    if index is not None:
        result["index"] = index
    return result


def has_loop_exit(circuit):
    from qiskit.circuit import BreakLoopOp, ContinueLoopOp, ControlFlowOp, ForLoopOp, WhileLoopOp

    for item in circuit.data:
        operation = item.operation
        if isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
            return True
        if (isinstance(operation, ControlFlowOp) and not isinstance(operation, (ForLoopOp, WhileLoopOp))
                and any(has_loop_exit(block) for block in operation.blocks)):
            return True
    return False
