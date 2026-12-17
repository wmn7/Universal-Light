grammar TSL;

program : (scenario | training | dataset | rule_decl)* EOF ;

scenario : 'scenario' ID ('extends' ID)? LBRACE scen_stmt* RBRACE ;

scen_stmt
    : 'intersection' ID                            # IntersectionStmt
    | 'sumocfg' STRING                             # SumocfgStmt
    | 'nets' files                                 # NetsStmt
    | 'routes' files                               # RoutesStmt
    | 'start_time' NUMBER                          # StartTimeStmt
    | 'edges' string_list                          # EdgesStmt
    | 'connection' label COLON string_list         # ConnectionStmt
    ;

files       : NUMBER RANGE NUMBER | string_list ;
string_list : STRING (COMMA STRING)* ;
label       : ID (MINUS ID)* ;

dataset : 'dataset' ID ASSIGN ID (COMMA ID)* ;

training : 'training' ID ('extends' ID)? LBRACE train_stmt* RBRACE ;

train_stmt
    : 'use' ID                                     # UseStmt
    | 'duration' NUMBER                            # DurationStmt
    | 'workers' NUMBER                             # WorkersStmt
    | 'timesteps' NUMBER                           # TimestepsStmt
    | 'batch_size' NUMBER                          # BatchSizeStmt
    | 'rollout_steps' NUMBER                       # RolloutStepsStmt
    | 'epochs' NUMBER                              # EpochsStmt
    | 'learning_rate' lr_mode LPAREN NUMBER RPAREN # LearningRateStmt
    | 'extractor' ID                               # ExtractorStmt
    | 'features' NUMBER                            # FeaturesStmt
    | 'augment' ID ('on' | 'off')                  # AugmentStmt
    ;

lr_mode : 'linear' | 'constant' ;

rule_decl
    : 'rule' ID ('priority' NUMBER)? COLON 'when' expr 'then' action (COMMA action)* SEMI ;

action : 'keep' | 'change' | 'defer' | 'extend' NUMBER | 'alert' STRING ;

expr
    : expr op=(MUL | DIV) expr                     # MulDiv
    | expr op=(PLUS | MINUS) expr                  # AddSub
    | expr op=(LT | LE | GT | GE | EQ | NE) expr   # Compare
    | NOT expr                                     # NotExpr
    | expr AND expr                                # AndExpr
    | expr OR expr                                 # OrExpr
    | LPAREN expr RPAREN                           # Parens
    | NUMBER                                       # NumberLit
    | ID                                           # MetricRef
    ;

AND : 'and' ;
OR  : 'or' ;
NOT : 'not' ;

LBRACE : '{' ;
RBRACE : '}' ;
LPAREN : '(' ;
RPAREN : ')' ;
COMMA  : ',' ;
COLON  : ':' ;
SEMI   : ';' ;
ASSIGN : '=' ;
PLUS   : '+' ;
MINUS  : '-' ;
MUL    : '*' ;
DIV    : '/' ;
LT     : '<' ;
LE     : '<=' ;
GT     : '>' ;
GE     : '>=' ;
EQ     : '==' ;
NE     : '!=' ;
RANGE  : '..' ;

STRING : '"' ~["\r\n]* '"' ;
NUMBER : [0-9]+ ('.' [0-9]+)? ([eE] [+\-]? [0-9]+)? ;
ID     : [A-Za-z_] [A-Za-z0-9_]* ;

COMMENT : '#' ~[\r\n]* -> skip ;
WS      : [ \t\r\n]+ -> skip ;
