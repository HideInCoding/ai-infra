https://edotor.net/

```
digraph ComputationalGraph {
    rankdir=LR;
    node [fontname="Helvetica", fontsize=10];
    
    // 输入节点
    v_neg1 [label="v₋₁ = x₁\n(3)", shape=ellipse, style=filled, fillcolor="#E3F2FD"];
    v_0    [label="v₀ = x₂\n(-4)", shape=ellipse, style=filled, fillcolor="#E3F2FD"];
    
    // 算子节点
    op_mul [label="×", shape=circle, style=filled, fillcolor="#FFE0B2"];
    op_ln  [label="ln", shape=circle, style=filled, fillcolor="#FFE0B2"];
    op_add [label="+", shape=circle, style=filled, fillcolor="#FFE0B2"];
    op_sub [label="-", shape=circle, style=filled, fillcolor="#FFE0B2"];
    
    // 中间变量节点
    v1 [label="v₁ = -12", shape=box, style=filled, fillcolor="#F3E5F5"];
    v2 [label="v₂ = 1.1", shape=box, style=filled, fillcolor="#F3E5F5"];
    v3 [label="v₃ = -16", shape=box, style=filled, fillcolor="#F3E5F5"];
    v4 [label="v₄ = -17.1", shape=box, style=filled, fillcolor="#F3E5F5"];
    
    // 输出节点
    y  [label="y = -17.1", shape=ellipse, style=filled, fillcolor="#C8E6C9"];
    
    // 建边
    v_neg1 -> op_mul;
    v_0    -> op_mul;
    op_mul -> v1;
    
    v_neg1 -> op_ln;
    op_ln  -> v2;
    
    v1     -> op_add;
    v_0    -> op_add;
    op_add -> v3;
    
    v3     -> op_sub;
    v2     -> op_sub;
    op_sub -> v4;
    
    v4     -> y;
}
```