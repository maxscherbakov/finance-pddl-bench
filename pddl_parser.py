import re


# ==========================================
# Парсер PDDL <-> AST (LISP-дерево)
# ==========================================
def strip_comments(text):
    return re.sub(r';.*$', '', text, flags=re.MULTILINE)


def parse_pddl(pddl_str):
    pddl_str = strip_comments(pddl_str)
    tokens = pddl_str.replace('(', ' ( ').replace(')', ' ) ').split()

    def parse_tokens(tokens):
        if not tokens:
            raise SyntaxError('Unexpected EOF')
        token = tokens.pop(0)
        if token == '(':
            lst = []
            while tokens[0] != ')':
                lst.append(parse_tokens(tokens))
            tokens.pop(0)
            return lst
        elif token == ')':
            raise SyntaxError('Unexpected )')
        else:
            return token

    ast = []
    while tokens:
        ast.append(parse_tokens(tokens))
    return ast[0] if len(ast) == 1 else ast


def unparse_pddl(ast, level=0):
    if isinstance(ast, list):
        if not ast: return "()"
        header = ast[0]

        # Форматирование для (define ...)
        if isinstance(header, str) and header == 'define':
            inner = "".join(unparse_pddl(x, level+1) for x in ast[1:])
            return f"(define {inner}\n)"

        elif isinstance(header, str) and header.startswith(':'):
            indent = '  ' * level

            # Умный перенос для списков с типами (чтобы не было каши)
            if header in [':objects', ':types', ':constants']:
                res = f"\n{indent}({header}"
                sub_indent = '\n' + '  ' * (level + 1)
                i = 1
                current_line = []
                while i < len(ast):
                    if ast[i] == '-':
                        res += sub_indent + " ".join(current_line) + f" - {ast[i+1]}"
                        current_line = []
                        i += 2
                    else:
                        current_line.append(str(ast[i]))
                        i += 1
                if current_line:
                    res += sub_indent + " ".join(current_line)
                res += ")"
                return res

            # Каждое условие/факт с новой строки
            elif header in [':init', ':predicates']:
                res = f"\n{indent}({header}"
                sub_indent = '\n' + '  ' * (level + 1)
                for item in ast[1:]:
                    res += sub_indent + unparse_pddl(item, level+1).lstrip('\n ')
                res += ")"
                return res

            # Красивое форматирование действий
            elif header == ':action':
                res = f"\n{indent}({header} {ast[1]}"
                sub_indent = '\n' + '  ' * (level + 1)
                i = 2
                while i < len(ast):
                    res += sub_indent + f"{ast[i]} {unparse_pddl(ast[i+1], level+2).lstrip('\n ')}"
                    i += 2
                res += ")"
                return res

            else:
                inner = " ".join(unparse_pddl(x, level+1).lstrip('\n ') for x in ast[1:])
                return f"\n{indent}({header} {inner})"
        else:
            inner = " ".join(unparse_pddl(x, level) for x in ast)
            return f"({inner})"
    else:
        return str(ast)


# Историческое имя для сериализации AST
dump_pddl = unparse_pddl


def replace_pred_in_ast(ast, old_name, new_name, extra_arg=None):
    """Рекурсивно ищет предикат old_name и меняет его на new_name + extra_arg"""
    if isinstance(ast, list):
        if len(ast) > 0 and ast[0] == old_name:
            ast[0] = new_name
            if extra_arg:
                ast.append(extra_arg)
        else:
            for item in ast:
                replace_pred_in_ast(item, old_name, new_name, extra_arg)


def add_to_precondition(action_ast, new_cond):
    if ':precondition' not in action_ast:
        action_ast.extend([':precondition', ['and', new_cond]])
        return
    idx = action_ast.index(':precondition')
    precond = action_ast[idx+1]
    if not precond:
        action_ast[idx+1] = ['and', new_cond]
    elif precond[0] == 'and':
        precond.append(new_cond)
    else:
        action_ast[idx+1] = ['and', precond, new_cond]
