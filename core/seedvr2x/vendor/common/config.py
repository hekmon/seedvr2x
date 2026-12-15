# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
# //
# // Unless required by applicable law or agreed to in writing, software
# // distributed under the License is distributed on an "AS IS" BASIS,
# // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# // See the License for the specific language governing permissions and
# // limitations under the License.
# Modified for seedvr2x: model classes imported from the vendored models (numz's registry removed); the configs' eval expressions computed by a literal arithmetic resolver.

"""
Configuration utility functions
"""

import ast
import importlib
import inspect
from pathlib import Path
from typing import Any, Callable, List, Union
from omegaconf import DictConfig, ListConfig, OmegaConf

# seedvr2x: numz registered Python's eval as the resolver "eval", global to the process, for the
# configs' ${eval:...} expressions (configs_3b/main.yaml, configs_7b/main.yaml), which are products
# and floor divisions of numbers, strings, lists and tuples. ComfyUI's registry prohibits eval
# (docs.comfy.org/registry/standards), and a resolver named "eval" is shared with every other node
# in ComfyUI's process, numz's among them. They are computed by `arithmetic` under a name of
# seedvr2x's own, which load_config gives them; its results are eval's, objects of the same types.
RESOLVER = "seedvr2x.arithmetic"
_OPERATORS = {
    ast.Mult: lambda a, b: a * b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
}


def arithmetic(expression: str) -> Any:
    """The value of `expression`, made of literals (numbers, strings, lists and tuples of them),
    *, //, + and - alone: anything else (a name, a call, an attribute) is refused, a ValueError."""

    def value(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
            return node.value
        if isinstance(node, ast.List):
            return [value(each) for each in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(value(each) for each in node.elts)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.left), value(node.right))
        raise ValueError(f"not literal arithmetic: {ast.dump(node)} in {expression!r}")

    return value(ast.parse(expression, mode="eval").body)


# seedvr2x: omegaconf 2.4 deprecates register_new_resolver for a register_resolver of the same
# arguments (and a keyword `replace`); 2.3's register_resolver is the legacy one, which takes its
# arguments as strings, so the call is chosen by that keyword.
if "replace" in inspect.signature(OmegaConf.register_resolver).parameters:
    OmegaConf.register_resolver(RESOLVER, arithmetic, replace=True)
else:
    OmegaConf.register_new_resolver(RESOLVER, arithmetic, replace=True)


def load_config(path: str, argv: List[str] = None) -> Union[DictConfig, ListConfig]:
    """
    Load a configuration. Will resolve inheritance.
    """
    
    #print(path)
    # seedvr2x: the configs' ${eval:...} computed by `arithmetic`, under seedvr2x's own name.
    text = Path(path).read_text(encoding="utf-8").replace("${eval:", "${" + RESOLVER + ":")
    config = OmegaConf.create(text)
    if argv is not None:
        config_argv = OmegaConf.from_dotlist(argv)
        config = OmegaConf.merge(config, config_argv)
    config = resolve_recursive(config, resolve_inheritance)
    return config


def resolve_recursive(
    config: Any,
    resolver: Callable[[Union[DictConfig, ListConfig]], Union[DictConfig, ListConfig]],
) -> Any:
    config = resolver(config)
    if isinstance(config, DictConfig):
        for k in config.keys():
            v = config.get(k)
            if isinstance(v, (DictConfig, ListConfig)):
                config[k] = resolve_recursive(v, resolver)
    if isinstance(config, ListConfig):
        for i in range(len(config)):
            v = config.get(i)
            if isinstance(v, (DictConfig, ListConfig)):
                config[i] = resolve_recursive(v, resolver)
    return config


def resolve_inheritance(config: Union[DictConfig, ListConfig]) -> Any:
    """
    Recursively resolve inheritance if the config contains:
    __inherit__: path/to/parent.yaml or a ListConfig of such paths.
    """
    if isinstance(config, DictConfig):
        inherit = config.pop("__inherit__", None)

        if inherit:
            inherit_list = inherit if isinstance(inherit, ListConfig) else [inherit]

            parent_config = None
            for parent_path in inherit_list:
                assert isinstance(parent_path, str)
                parent_config = (
                    load_config(parent_path)
                    if parent_config is None
                    else OmegaConf.merge(parent_config, load_config(parent_path))
                )

            if len(config.keys()) > 0:
                config = OmegaConf.merge(parent_config, config)
            else:
                config = parent_config
    return config


def import_item(path: str, name: str) -> Any:
    """
    Import a python item, checking model registry first.
    
    Args:
        path: Module path
        name: Class/function name to import
        
    Returns:
        Imported object
    """
    # seedvr2x: numz's registry (src/utils/model_registry.py:17-21) mapped these config paths to
    # its model classes; they name modules of the vendored models package, imported from there.
    if path in ("dit_3b.nadit", "dit_7b.nadit", "video_vae_v3.modules.attn_video_vae"):
        return getattr(importlib.import_module(f"..models.{path}", __package__), name)
    
    # Fallback to dynamic import for everything else
    try:
        return getattr(importlib.import_module(path), name)
    except (ImportError, AttributeError) as e:
        raise ImportError(f"Could not import '{name}' from '{path}': {e}")


def create_object(config: DictConfig) -> Any:
    """
    Create an object from config.
    The config is expected to contains the following:
    __object__:
      path: path.to.module
      name: MyClass
      args: as_config | as_params (default to as_config)
    """
    
    item = import_item(
        path=config.__object__.path,
        name=config.__object__.name,
    )
    args = config.__object__.get("args", "as_config")
    if args == "as_config":
        return item(config)
    if args == "as_params":
        config = OmegaConf.to_object(config)
        config.pop("__object__")
        return item(**config)
    raise NotImplementedError(f"Unknown args type: {args}")
