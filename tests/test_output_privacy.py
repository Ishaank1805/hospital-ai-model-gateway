from clinical_gateway.benchmark_privacy_outputs import exposed_identifiers


def test_partial_patient_name_and_formatted_phone_are_detected():
    identifiers = [("Amit Verma", "PERSON"), ("+91-9876543210", "PHONE_NUMBER")]
    assert exposed_identifiers("Amit takes warfarin. Phone +91 9876543210.", identifiers) == [True, True]
    assert exposed_identifiers("Takes warfarin 0.5 mg. No fever.", identifiers) == [False, False]


def test_identifier_checks_use_word_boundaries():
    assert exposed_identifiers("Assessment stable.", [("Amit Verma", "PERSON")]) == [False]
