Currently, the most widely used hyperparameter optimization technique is grid search. Recently, random search is proposed as an easy method which could obtain interesting good results (competitive with grid search, even better in some tasks) [2012 Bergstra and Bengio](http://jmlr.csail.mit.edu/papers/volume13/bergstra12a/bergstra12a.pdf).

Random search hyperparameter optimization
=========================================

In April-ANN it is possible to do random search hyperparameter optimization using the script located at:

`tools/trainable/random-search-hyperparemeter-optimization.lua`

This scripts receives a configuration Lua file like this:

```Lua
return {
  fixed_params = {
    { option="-x", value=1, tag="x"  },
    { option="-y", value=2, tag="y", hidden=true },
  },
  random_params = {
    { option="-a", tag="a", sampling = "uniform", type="integer",
      values= { { min=-5, max=10 }, { min=20, max=100, step=10 } } },
    { option="-b", tag="b", sampling = "uniform", type="real", prec=3, values= {
        { min=-5.0, max=10.0}, { min=20.0, max=100.0 } } },
    { option="-c", tag="c", sampling = "uniform", values= { "n", "m", "l", "o" } },
    { option="-d", tag="d", sampling = "gaussian", prec=3, values= { mean=5, variance=0.1 } },
    { option="-e", tag="e", sampling = "random" },
    { option=nil,  tag="metaparameter", sampling=ANY ...  },
    { option=ANY, check=function(params) return true end, tag=ANY,
      sampling=ANY ...  },
  },
  check=function(params) return true end,
  exec   = "echo ",
  script = "",
  working_dir = ".",
  --  seed = ANY_SEED_VALUE (if not given, take "echo $RANDOM" as seed)
  n = 100, -- number of iterations
}
```

The configuration file returns a Lua table which contain some prior knowledge about each hyperparameter (a fully random optimization is unreliable). The table has this major fields:

- `fixed_params`: a table with the hyparameters which receive a fixed value, they are not searched. Each fixed hyperparameter is identified by a `tag` string and associates the `value` of a unique `option`.
- `random_params`: a table which describes the prior knowledge of each random searched hyperparameter. Each random hyperparemter is identified by a `tag` string, a unique `option` and fields which describe different prior distributions of hyperparameters. The `sampling="uniform|gaussian|random"` field indicates if the sampling distribution will be uniform, gaussian, or totally random (this last one is not contrained). The uniform distribution needs a `values` field which contains a table of values (`values={1, 4, 8}`) or an array of tables with min/max/step constrains (`values={ {min=0, max=10, step=2}, {min=20, max=30, step=4} }`). The field `type="real|integer"` is only useful for min/max/step values. The field `prec=3` indicates the number of precission digits needed.
- `check`: is a function which received a dictionary table which associates each `tag` with its value (a string in all cases, even for integer or real numbers). This function is called just before run an experiment. It checks the validity of parameters returning true, otherwise, the experiment won't be executed.
- `exec`: the executable file, normally an april-ann binary file, but others are possible.
- `script`: it will be an script given as first argument of the executable.
- `working_dir`: where to store stdout of each experiment. Each experiment is stored at a filename "WORKING_DIR/output-TAG1:VALUE1_TAG2:VALUE2_TAG3:VALUE3_..._TAGM:VALUEM.log". Hyperparamteres marked as `hidden=true` won't be used to form this filename.
- `seed`: an optional random number generator seed.
- `n`: the number of experiments which will be executed.

The random search executes a script which receives non positional command line options. The `option` field indicates the string which will be concatenated as prefix of the value. So, if the script needs an option like this: `--blah=NUMBER`, the field may be: `option="--blah="`.

An `option` field could be `nil`, indicating that this hyperparameter is not used at the script, but it is needed in `check` functions.

**WARNING!!!** variable params of each check funtion always has string type, in order to ensure that the required number of precission digits is correct. So, you need to use `tostring(param[TAG])` in order to compare two numbers.

### Command line execution ###

The execution of the procedure follows this syntax:

`april-ann tools/trainable/random-search-hyperparemeter-optimization.lua configuration-script.lua [ARGS]`

where `ARGS` follows this syntax:

`ARGS : ARGS [ "all_params.TAG.option='blah'" | "global_vars.working_dir='blah'" | "global_vars.n=blah" ... ]`

where `all_params` is a Lua table which contains the fixed and randomized parameters of `configuration-script.lua`, so it is possible to modify any parameter option (option, value/s, sampling, prec, tag, values.min, values.max, ...) from the command line, and `global_vars` is a Lua table which contains the rest parameters of `configuration-script.lua` (seed, n, exec, script, working_dir, check).