"""Dog bridge: chain a dog-specific audio encoder into a text-trained space and pick the words that cover it.

    Y = projection(dog2vec(x))            projection fitted on clips embedded by both dog2vec and CLAP (paired)
    words = select(Y, CLAP_text(vocab))   the subset of a large vocabulary that covers Y

`store` reads the shared embedding stores, `projection` fits the maps, `selection` holds the word-selection
algorithms, `metrics` scores maps and word sets. Entry point: pipeline/alignment/scripts/dog_bridge.py.
Everything is torch + numpy + scipy (runs in the hk-text env, on CPU or GPU).
"""
