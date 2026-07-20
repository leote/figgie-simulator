"""Deck configuration and goal-suit rules."""

from figgie.cards import (
    Suit, SUITS, DECK_CONFIGS, twelve_suit_of, goal_suit_of, bonus_of,
)


def test_twelve_unique_configs():
    assert len(DECK_CONFIGS) == 12
    assert len(set(DECK_CONFIGS)) == 12


def test_each_config_is_well_formed():
    for c in DECK_CONFIGS:
        assert sum(c) == 40
        assert sorted(c) == [8, 10, 10, 12]


def test_goal_suit_is_same_color_partner_never_the_twelve():
    for c in DECK_CONFIGS:
        twelve = twelve_suit_of(c)
        goal = goal_suit_of(c)
        assert goal == twelve.same_color_partner
        assert goal.color == twelve.color
        assert goal != twelve
        assert c[goal] in (8, 10)          # goal suit never has 12


def test_uniform_prior_each_suit_goal_a_quarter():
    counts = {s: 0 for s in SUITS}
    for c in DECK_CONFIGS:
        counts[goal_suit_of(c)] += 1
    assert all(v == 3 for v in counts.values())   # 3/12 = 1/4 each


def test_bonus_matches_goal_size():
    for c in DECK_CONFIGS:
        goal = goal_suit_of(c)
        expected = 120 if c[goal] == 8 else 100
        assert bonus_of(c) == expected


def test_known_deck_breakdown():
    # Deck 1 from figgie.com: S12 C10 H10 D8, bonus $100, goal = clubs.
    c = (12, 10, 10, 8)
    assert c in DECK_CONFIGS
    assert goal_suit_of(c) == Suit.CLUBS
    assert bonus_of(c) == 100
    # Deck 3: S12 C8 H10 D10, bonus $120, goal = clubs (8 cards).
    c = (12, 8, 10, 10)
    assert c in DECK_CONFIGS
    assert goal_suit_of(c) == Suit.CLUBS
    assert bonus_of(c) == 120
