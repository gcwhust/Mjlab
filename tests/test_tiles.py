from mjlab.tiles import counts, fresh_wall, tile_type


def test_physical_wall_has_108_unique_tiles_and_four_of_each_type():
    wall = fresh_wall()
    assert len(wall) == len(set(wall)) == 108
    assert counts(tile_type(tile_id) for tile_id in wall) == (4,) * 27
