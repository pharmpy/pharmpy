# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest

from pharmpy.basic import Expr
from pharmpy.model import Bolus, DataVariable
from pharmpy.model.trial_design import Administration, Arm, Observations, TrialDesign


def test_observations():
    dv = DataVariable("CONC", "dv", "ratio")
    obs1 = Observations(dv, 0.0, (0.0, 1.0, 2.0))
    obs2 = Observations.create(dv, 0.0, [0.0, 1.0, 2.0])
    assert obs1 == obs2
    assert obs1 == obs1
    assert obs1 != 1.0
    assert hash(obs1) == hash(obs2)
    assert repr(obs1) == 'Observations(CONC, 0.0, (0.0, 1.0, 2.0))'

    dv2 = DataVariable("DV", "dv", "ratio")
    assert obs1.replace(variable=dv2).variable == dv2
    assert obs1.replace(start_time=1.0).start_time == 1.0
    assert obs1.replace(time_points=[2.0]).time_points == (2.0,)

    d = {
        'class': 'Observations',
        'variable': {
            'count': False,
            'name': 'CONC',
            'properties': {},
            'scale': 'ratio',
            'type': 'dv',
        },
        'start_time': 0.0,
        'time_points': (0.0, 1.0, 2.0),
    }
    assert obs1.to_dict() == d
    assert Observations.from_dict(d) == obs1


def test_administration():
    amt = DataVariable("AMT", "dose", "ratio")
    dose = Bolus.create(100)
    adm1 = Administration(amt, dose, 0.0, (0.0, 1.0, 2.0))
    assert adm1.start_time == 0.0
    assert adm1.end_time == 2.0
    assert not adm1.is_placebo()
    adm2 = Administration.create(amt, dose, 0.0, [0.0, 1.0, 2.0])
    assert adm1 == adm2
    assert adm1 == adm1
    assert adm1 != 1.0
    assert hash(adm1) == hash(adm2)
    assert repr(adm1) == 'Administration(AMT, Bolus(100, admid=1), 0.0, (0.0, 1.0, 2.0))'

    amt2 = DataVariable("DOSE", "dose", "ratio")
    dose2 = Bolus.create(10 * Expr.symbol("WGT"))
    assert adm1.replace(variable=amt2).variable == amt2
    assert adm1.replace(start_time=1.0).start_time == 1.0
    assert adm1.replace(time_points=[2.0]).time_points == (2.0,)
    assert adm1.replace(dose=dose2).dose == dose2

    d = {
        'class': 'Administration',
        'variable': {
            'count': False,
            'name': 'AMT',
            'properties': {},
            'scale': 'ratio',
            'type': 'dose',
        },
        'dose': {'class': 'Bolus', 'amount': 'Integer(100)', 'admid': 1},
        'start_time': 0.0,
        'time_points': (0.0, 1.0, 2.0),
    }
    assert adm1.to_dict() == d
    assert Administration.from_dict(d) == adm1

    dose3 = Bolus.create(0)
    dose4 = Bolus.create(0.0)
    adm = Administration.create(amt, dose3, 0.0, [0.0, 1.0, 2.0])
    assert adm.is_placebo()
    adm = Administration.create(amt, dose4, 0.0, [0.0, 1.0, 2.0])
    assert adm.is_placebo()


def test_empty_arm():
    arm = Arm.create(name="MYARM", size=20, activities=[])
    assert arm.start_time == 0.0
    assert arm.end_time == 0.0


def test_arm():
    dv = DataVariable("CONC", "dv", "ratio")
    obs1 = Observations(dv, 0.0, (0.0, 1.0, 2.0))
    arm1 = Arm(name="Arm1", size=50, activities=(obs1,))
    assert arm1.start_time == 0.0
    assert arm1.end_time == 2.0
    arm2 = Arm.create(name="Arm1", size=50, activities=[obs1])

    with pytest.raises(TypeError):
        Arm.create(name=23, size=50, activities=[obs1])
    with pytest.raises(TypeError):
        Arm.create(name="Arm1", size="ARM", activities=[obs1])

    assert arm1 == arm1
    assert arm1 == arm2
    assert hash(arm1) == hash(arm2)
    assert arm1 != 23

    obs2 = Observations(dv, 0.0, (1.0, 3.0))
    assert arm1.replace(size=75).size == 75
    assert arm1.replace(activities=(obs2,)).activities == (obs2,)

    amt = DataVariable("AMT", "dose", "ratio")
    dose = Bolus.create(100)
    adm1 = Administration(amt, dose, 0.0, (0.0, 1.0, 2.0))
    arm4 = Arm.create(name="Arm4", size=50, activities=[obs1, adm1])
    assert arm4.start_time == 0.0

    d = {
        'name': 'Arm4',
        'size': 50,
        'activities': (
            {
                'class': 'Observations',
                'variable': {
                    'count': False,
                    'name': 'CONC',
                    'properties': {},
                    'scale': 'ratio',
                    'type': 'dv',
                },
                'start_time': 0.0,
                'time_points': (0.0, 1.0, 2.0),
            },
            {
                'class': 'Administration',
                'variable': {
                    'count': False,
                    'name': 'AMT',
                    'properties': {},
                    'scale': 'ratio',
                    'type': 'dose',
                },
                'dose': {'class': 'Bolus', 'amount': 'Integer(100)', 'admid': 1},
                'start_time': 0.0,
                'time_points': (0.0, 1.0, 2.0),
            },
        ),
    }

    assert arm4.to_dict() == d
    assert Arm.from_dict(d) == arm4

    assert len(arm1) == 1

    assert arm1[0] == obs1

    amt = DataVariable("AMT", "dose", "ratio")
    dose = Bolus.create(100)
    adm1 = Administration(amt, dose, 0.0, (0.0, 1.0, 2.0))

    arm3 = Arm.create(name="Arm3", size=75, activities=[obs1, obs2, adm1])
    assert len(arm3) == 3
    assert arm3[2] == adm1
    assert arm3[0:2] == Arm.create(name="Arm3", size=75, activities=[obs1, obs2])
    assert arm3[1:] == Arm.create(name="Arm3", size=75, activities=[obs2, adm1])

    assert obs1 + Arm.create(name="Arm3", size=75, activities=[obs2, adm1]) == arm3
    assert [obs1] + Arm.create(name="Arm3", size=75, activities=[obs2, adm1]) == arm3
    assert Arm.create(name="Arm3", size=75, activities=[obs1, obs2]) + adm1 == arm3
    assert Arm.create(name="Arm3", size=75, activities=[obs1, obs2]) + [adm1] == arm3

    with pytest.raises(TypeError):
        23 + arm3

    with pytest.raises(TypeError):
        arm3 + "a"

    with pytest.raises(TypeError):
        arm3 + 1

    assert repr(arm1) == "Arm(name=Arm1, size=50, (Observations(CONC, 0.0, (0.0, 1.0, 2.0)),))"


def test_arm_is_placebo():
    dv = DataVariable("CONC", "dv", "ratio")
    obs1 = Observations(dv, 0.0, (0.0, 1.0, 2.0))
    amt = DataVariable("AMT", "dose", "ratio")
    dose = Bolus.create(100)
    adm1 = Administration(amt, dose, 0.0, (0.0, 1.0, 2.0))
    arm1 = Arm.create(name="Arm1", size=50, activities=[obs1, adm1])

    assert not arm1.is_placebo()

    dose = Bolus.create(0)
    adm2 = Administration(amt, dose, 0.0, (0.0, 1.0, 2.0))
    arm2 = Arm.create(name="Arm2", size=50, activities=[obs1, adm2])

    assert arm2.is_placebo()


def test_trialdesign():
    dv = DataVariable("CONC", "dv", "ratio")
    idv = DataVariable.create("TIME", "idv", "ratio", properties={'unit': 'h'})
    arm = DataVariable.create("ARM", "arm", "nominal")
    obs1 = Observations(dv, 0.0, (0.0, 1.0, 2.0))
    amt = DataVariable("AMT", "dose", "ratio")
    dose = Bolus.create(100)
    adm1 = Administration(amt, dose, 0.0, (0.0, 1.0, 2.0))
    arm1 = Arm.create(name="Arm1", size=50, activities=[obs1, adm1])

    dose2 = Bolus.create(200)
    adm2 = Administration(amt, dose2, 0.0, (0.0, 1.0, 2.0))
    arm2 = Arm.create(name="Arm2", size=50, activities=[obs1, adm2])

    td = TrialDesign((arm1, arm2), independent_variable=idv, arm_variable=arm)
    assert td == td
    assert td != "a"

    td2 = TrialDesign.create((arm1, arm2), independent_variable=idv, arm_variable=arm)
    assert td == td2
    assert hash(td) == hash(td2)

    assert td.replace(arms=(arm2, arm1)).arms == (arm2, arm1)
    idv2 = DataVariable.create("TAJM", "idv", "ratio")
    assert td.replace(independent_variable=idv2, arm_variable=arm).independent_variable == idv2

    d = {
        'arms': (
            {
                'name': 'Arm1',
                'activities': (
                    {
                        'class': 'Observations',
                        'start_time': 0.0,
                        'time_points': (
                            0.0,
                            1.0,
                            2.0,
                        ),
                        'variable': {
                            'count': False,
                            'name': 'CONC',
                            'properties': {},
                            'scale': 'ratio',
                            'type': 'dv',
                        },
                    },
                    {
                        'class': 'Administration',
                        'dose': {
                            'admid': 1,
                            'amount': 'Integer(100)',
                            'class': 'Bolus',
                        },
                        'start_time': 0.0,
                        'time_points': (
                            0.0,
                            1.0,
                            2.0,
                        ),
                        'variable': {
                            'count': False,
                            'name': 'AMT',
                            'properties': {},
                            'scale': 'ratio',
                            'type': 'dose',
                        },
                    },
                ),
                'size': 50,
            },
            {
                'name': 'Arm2',
                'activities': (
                    {
                        'class': 'Observations',
                        'start_time': 0.0,
                        'time_points': (
                            0.0,
                            1.0,
                            2.0,
                        ),
                        'variable': {
                            'count': False,
                            'name': 'CONC',
                            'properties': {},
                            'scale': 'ratio',
                            'type': 'dv',
                        },
                    },
                    {
                        'class': 'Administration',
                        'dose': {
                            'admid': 1,
                            'amount': 'Integer(200)',
                            'class': 'Bolus',
                        },
                        'start_time': 0.0,
                        'time_points': (
                            0.0,
                            1.0,
                            2.0,
                        ),
                        'variable': {
                            'count': False,
                            'name': 'AMT',
                            'properties': {},
                            'scale': 'ratio',
                            'type': 'dose',
                        },
                    },
                ),
                'size': 50,
            },
        ),
        'independent_variable': {
            'count': False,
            'name': 'TIME',
            'properties': {
                'unit': 'h',
            },
            'scale': 'ratio',
            'type': 'idv',
        },
        'arm_variable': {
            'count': False,
            'name': 'ARM',
            'properties': {},
            'scale': 'nominal',
            'type': 'arm',
        },
    }

    assert td.to_dict() == d
    assert TrialDesign.from_dict(d) == td

    assert len(td) == 2
    assert td[0] == arm1
    assert td["Arm1"] == arm1
    with pytest.raises(KeyError):
        td["zzxxyy"]
    assert td[0:] == td

    with pytest.raises(ValueError):
        # Arm1 name in both
        td + arm1

    arm1 = arm1.replace(name="Arm11")
    assert len(td + arm1) == 3
    assert len(td + (arm1,)) == 3
    assert len(arm1 + td) == 3
    assert len([arm1] + td) == 3

    with pytest.raises(TypeError):
        23 + td
    with pytest.raises(TypeError):
        td + 23
    with pytest.raises(TypeError):
        td + "a"

    with pytest.raises(TypeError):
        TrialDesign.create((arm1, arm2), independent_variable=23, arm_variable=arm)

    with pytest.raises(TypeError):
        TrialDesign.create((arm1, arm2), independent_variable=idv, arm_variable=23)

    assert isinstance(repr(td), str)

    td = TrialDesign.create(arms=(), independent_variable=idv, arm_variable=arm)
    empty_repr = repr(td)
    empty_arm = Arm.create(name="Empty", size=20, activities=())
    td = TrialDesign.create(arms=(empty_arm,), independent_variable=idv, arm_variable=arm)
    empty_repr2 = repr(td)
    assert empty_repr == empty_repr2


def test_render_trial_design():
    dv = DataVariable.create("CONC", "dv", "ratio", properties={'unit': 'mg/L'})
    idv = DataVariable.create("TIME", "idv", "ratio", properties={'unit': 'h'})
    armvar = DataVariable.create("ARM", "arm", "nominal")
    obs = Observations.create(dv, 0.50, (0.0, 1.0, 2.0))
    obs2 = Observations.create(dv, 2.0, (0.0, 1.0))

    adm = DataVariable.create("AMT", "dose", "ratio", properties={'unit': 'mg'})
    dose = Bolus.create(100)
    dose2 = Bolus.create(0)
    admin = Administration.create(adm, dose, 0.0, [0.0, 1.0])
    admin2 = Administration.create(adm, dose2, 0.0, [0.0, 1.0])

    arm = Arm.create("Arm", 50, (obs, obs2, admin))

    arm2 = Arm.create("Arm2", 50, (obs, obs2, admin2))
    td = TrialDesign.create([arm, arm2], independent_variable=idv, arm_variable=armvar)

    s = repr(td)
    assert "Arm" in s

    dv = DataVariable.create("CONC", "dv", "ratio")
    obs = Observations.create(dv, 0, (0, 1, 2))
    arm = Arm.create("Arm", 50, (obs,))
    idv2 = DataVariable.create("TIME", "idv", "ratio")
    td = TrialDesign.create([arm], independent_variable=idv2, arm_variable=armvar)
    repr(td)

    obs1 = Observations.create(dv, 0.0, (0.0, 1.0, 6.0))
    obs2 = Observations.create(dv, 12.0, (0.0, 1.0, 6.0))
    admin = Administration.create(adm, dose, 0.0, [0.0, 1.0])
    arm = Arm.create("Drug", 100, (admin, obs1, obs2))
    td = TrialDesign.create([arm], independent_variable=idv, arm_variable=armvar)
    repr(td)

    arm2 = Arm.create("Empty", 100, ())
    td = TrialDesign.create([arm, arm2], independent_variable=idv, arm_variable=armvar)
    repr(td)

    from pharmpy.model.trial_design import EmptyBlock

    block = EmptyBlock(23)
    assert block.min_char_size == 0

    adm = DataVariable.create("AMT", "dose", "ratio", properties={'unit': 'mg'})
    dose1 = Bolus.create(100, admid=1)
    dose2 = Bolus.create(200, admid=2)
    admin1 = Administration.create(adm, dose1, 0.0, [0.0, 1.0])
    admin2 = Administration.create(adm, dose2, 0.0, [0.0, 1.0])
    arm = Arm.create("Arm", 50, (admin1, admin2))
    idv = DataVariable.create("TIME", "idv", "ratio")
    td = TrialDesign.create([arm], independent_variable=idv, arm_variable=armvar)
    repr(td)


@pytest.mark.parametrize(
    'arms,answer',
    [
        ((), True),
        ((Arm.create(name="Arm", size=50, activities=()),), True),
        (
            (
                Arm.create(name="Arm1", size=20, activities=()),
                Arm.create(name="Arm2", size=10, activities=()),
            ),
            True,
        ),
        (
            (
                Arm.create(name="Arm1", size=20, activities=()),
                Arm.create(
                    name="Arm2",
                    size=10,
                    activities=(
                        Observations.create(
                            DataVariable.create("CONC", "dv", "ratio"),
                            start_time=0,
                            time_points=(0, 1, 2),
                        ),
                    ),
                ),
            ),
            False,
        ),
    ],
)
def test_is_empty(arms, answer):
    idv = DataVariable.create("TIME", "idv", "ratio")
    arm = DataVariable.create("ARM", "arm", "nominal")
    td = TrialDesign.create(arms=arms, independent_variable=idv, arm_variable=arm)
    assert td.is_empty is answer


def test_replace_arm():
    idv = DataVariable.create("TIME", "idv", "ratio")
    arm = DataVariable.create("ARM", "arm", "nominal")
    arm1 = Arm.create(name="Arm1", size=20, activities=())
    arm2 = Arm.create(name="Arm2", size=10, activities=())
    arm3 = Arm.create(name="Arm1", size=15, activities=())
    arms = (arm1, arm2)

    td = TrialDesign.create(arms=arms, independent_variable=idv, arm_variable=arm)
    td = td.replace_arm(arm3)
    assert td[0].name == "Arm1"
    assert td[0].size == 15
    assert td[1].name == "Arm2"
    assert td[1].size == 10
