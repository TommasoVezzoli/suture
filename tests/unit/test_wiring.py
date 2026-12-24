"""
Consumer wiring helpers (`suture.engine._wiring`), used by both the cut and the
repair: entry normalisation, the offset arithmetic of a concatenated input,
the running input axis across several cuts, and the im2col row layout.
"""

from suture.engine import _wiring as wiring


def test_a_plain_name_and_a_dict_entry_normalise_alike():
    assert wiring.normalise_consumer_spec("conv.x", 64) == {
        "name": "conv.x", "offset": 0, "length": 64}
    entry = {"name": "c", "offset": 32, "length": 16}
    assert wiring.normalise_consumer_spec(entry, 64) == {
        "name": "c", "offset": 32, "length": 16}


def test_whole_input_consumer_keeps_the_producer_set_unchanged():
    whole = wiring.normalise_consumer_spec("c", 4)
    assert wiring.consumer_keep_abs(whole, [0, 2, 3], consumer_in_channels=4) == [0, 2, 3]


def test_concatenated_consumer_shifts_the_kept_filters_by_the_offset():
    # The producer fills channels 16..23 of a 24-channel input: the first 16
    # survive as they are, and filters 0, 3, 7 land on 16, 19, 23.
    part = {"name": "c", "offset": 16, "length": 8}
    got = wiring.consumer_keep_abs(part, [0, 3, 7], consumer_in_channels=24)
    assert got == list(range(16)) + [16, 19, 23]


def test_running_axis_matches_the_static_map_before_any_cut():
    cases = [({"name": "c", "offset": 0, "length": 4}, 4, [0, 2, 3]),
             ({"name": "c", "offset": 16, "length": 8}, 24, [0, 3, 7])]
    for spec, width, kept in cases:
        positions, _ = wiring.consumer_input_survivors(
            list(range(width)), spec["offset"], spec["length"], kept)
        assert positions == wiring.consumer_keep_abs(spec, kept, width)


def test_two_producers_of_one_cat_are_cut_in_turn():
    # Input = cat[A (channels 0-7), B (channels 8-15)]. Cutting A to 0, 2, 4, 6
    # moves B down to position 4; B's original offset 8 would then overrun the
    # 12-wide axis, so B's cut must be placed on the running axis.
    axis = list(range(16))
    after_a = [0, 2, 4, 6] + list(range(8, 16))
    positions, axis = wiring.consumer_input_survivors(axis, 0, 8, [0, 2, 4, 6])
    assert positions == after_a
    assert axis == after_a

    positions, axis = wiring.consumer_input_survivors(axis, 8, 8, [1, 3])
    assert positions == [0, 1, 2, 3, 5, 7]          # indices into the 12-wide axis
    assert axis == [0, 2, 4, 6, 9, 11]
    assert max(positions) < 12


def test_patch_rows_are_contiguous_blocks_in_channel_order():
    assert wiring.channel_patch_rows([0, 2, 5], 1, 1) == [0, 2, 5]           # 1x1: identity
    assert wiring.channel_patch_rows([1, 0], 2, 2) == [4, 5, 6, 7, 0, 1, 2, 3]
    assert wiring.channel_patch_rows([0, 2], 4, 1) == [0, 1, 2, 3, 8, 9, 10, 11]
