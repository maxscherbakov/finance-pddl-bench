import re

def parse_pddl(pddl_string):
    pddl_string = re.sub(r';.*', '', pddl_string)
    pddl_string = pddl_string.replace('(', ' ( ').replace(')', ' ) ')
    tokens = pddl_string.split()
    
    def read_from_tokens(tokens):
        if not tokens:
            raise SyntaxError('Unexpected EOF')
        token = tokens.pop(0)
        if token == '(':
            lst = []
            while tokens[0] != ')':
                lst.append(read_from_tokens(tokens))
            tokens.pop(0)
            return lst
        elif token == ')':
            raise SyntaxError('Unexpected )')
        else:
            return token

    res = []
    while tokens:
        res.append(read_from_tokens(tokens))
    return res[0] if len(res) == 1 else res

def dump_pddl(ast, indent=0):
    if isinstance(ast, str):
        return ast
    if not ast:
        return "()"
    
    head = ast[0]
    multiline_keywords = ['define', 'domain', 'problem', ':action', ':precondition', ':effect', 'and', ':types', ':constants', ':predicates', ':objects', ':init', ':goal']
    
    res = "("
    if isinstance(head, str) and head.lower() in multiline_keywords:
        res += dump_pddl(head)
        for item in ast[1:]:
            res += "\n" + "  " * (indent + 1) + dump_pddl(item, indent + 1)
        res += "\n" + "  " * indent + ")"
    else:
        res += " ".join([dump_pddl(item, indent) for item in ast]) + ")"
        
    return res