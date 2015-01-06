## Introduction

This package contains an implementation of ANNs by using a graph description.
The graph allow to declare *delayed* connections, which can be used to develop
recurrent neural networks as
[LSTMs](https://en.wikipedia.org/wiki/Long_short_term_memory) or
[Elman](https://en.wikipedia.org/wiki/Recurrent_neural_network#Elman_networks_and_Jordan_networks).

## Graph based ANNs

Graph ANNs are declared as instances of the class `ann.graph`. The ANN graph is
a model where nodes are ANN componentes (any object of `ann.components` and
objects defined in `ann.graph` and `ann.graph.blocks`). So, nodes have an input
and an output tokens, in the same way as ANN componentes receive a token and
produce as output another token. Nodes can receive any number of connections as
input and its output can be connected to other multiple nodes. When multiple
input connections are received, they are put together into a
`tokens.vector.bunch` instance. The graph implements properly the propagation of
gradients between the nodes, and uses the methods `forward`, `backprop` and
`compute_gradients` of the components in every node.

The graph object is considered itself as an ANN component, allowing to declare
graphs where nodes are other graphs. Every graph has two special nodes, 'input'
and 'output', which are used to connect the visible parts of the ANN.

In ANN graphs loops are allowed, but they cannot be made of normal connections,
and the concept of *delayed* connections is introduced (indeed, normal
connections are whose with `delay=0`). An ANN graph with delayed connections is
equivalent to the concept of Recurrent Neural Network (RNN in the following).

The training of RNNs is done following the Back-Propagation Trough Time (BPTT)
algorithm. RNNs have an special behavior in `forward` method, the graph takes
note of the state (input, output, gradient deltas, ...) for every node, allowing
to take as input the activation in any past instant. The `backprop` method
returns a `tokens.null` instance, that is, its output is none, this method just
annotates the given input error deltas for a future use. Calling the method
`compute_gradients` the error deltas given at `backprop` are propagated through
all the space and time, and the weight gradients are computed.

### Constructor

The constructor has the following syntax:

```g = ann.graph( name )```

### connect

```g:connect( source, destination, ..., delay )```

### delayed

```g:delayed( source, destination )```

This is equivalent to `g:connect(source, destination, 1)`.

### show_nodes

```g:show_nodes()```

### dot_graph

```g:dot_graph(filename)```

