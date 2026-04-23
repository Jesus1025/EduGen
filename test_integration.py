#!/usr/bin/env python3
"""
Script de validacion de integracion para EduGen.
Verifica que todos los modulos se carguen correctamente.
"""

import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

def test_imports():
    """Test that all modules import successfully."""
    print("Testing imports...")
    
    try:
        from backend.models.guide_schema import (
            GuideRequest, EvaluationRequest, BLOOM_LEVELS, 
            GUIDE_JSON_SCHEMA, EVALUATION_JSON_SCHEMA
        )
        print("[OK] Models imported successfully")
    except Exception as e:
        print("[FAIL] Failed to import models: " + str(e))
        return False
    
    try:
        from backend.services.guide_llm import (
            gemini_rest_generate_json, 
            openai_rest_generate_json,
            parse_json_object_from_llm_text
        )
        print("[OK] LLM services imported successfully")
    except Exception as e:
        print("[FAIL] Failed to import LLM services: " + str(e))
        return False
    
    try:
        from backend.services.guide_normalize import (
            normalize_generated_guide,
            normalize_level_key_name,
            _parse_edugen_line_guide
        )
        print("[OK] Normalization services imported successfully")
    except Exception as e:
        print("[FAIL] Failed to import normalization services: " + str(e))
        return False
    
    try:
        from backend.routes.guides import router as guides_router
        print("[OK] Guides router imported successfully")
    except Exception as e:
        print("[FAIL] Failed to import guides router: " + str(e))
        return False
    
    try:
        from backend.routes.evaluations import router as evaluations_router
        print("[OK] Evaluations router imported successfully")
    except Exception as e:
        print("[FAIL] Failed to import evaluations router: " + str(e))
        return False
    
    return True

def test_bloom_taxonomy():
    """Test that Bloom taxonomy is properly defined."""
    print("\nTesting Bloom taxonomy...")
    
    from backend.models.guide_schema import BLOOM_LEVELS
    
    expected_levels = {'recognize', 'understand', 'apply', 'analyze', 'evaluate', 'create'}
    actual_levels = set(BLOOM_LEVELS.keys())
    
    if expected_levels == actual_levels:
        print("[OK] Bloom levels defined correctly: " + str(list(actual_levels)))
        for level, data in BLOOM_LEVELS.items():
            if 'label' in data and 'description' in data:
                print("  - " + level + ": " + data['label'])
        return True
    else:
        print("[FAIL] Bloom levels mismatch. Expected " + str(expected_levels) + ", got " + str(actual_levels))
        return False

def test_routers():
    """Test that routers are properly configured."""
    print("\nTesting routers...")
    
    from backend.routes.guides import router as guides_router
    from backend.routes.evaluations import router as evaluations_router
    
    # Check router prefixes
    if guides_router.prefix == "/guide":
        print("[OK] Guides router prefix: " + guides_router.prefix)
    else:
        print("[FAIL] Guides router has unexpected prefix: " + guides_router.prefix)
        return False
    
    if evaluations_router.prefix == "/evaluation":
        print("[OK] Evaluations router prefix: " + evaluations_router.prefix)
    else:
        print("[FAIL] Evaluations router has unexpected prefix: " + evaluations_router.prefix)
        return False
    
    # Check that routes are defined
    guide_routes = [r.path for r in guides_router.routes]
    eval_routes = [r.path for r in evaluations_router.routes]
    
    print("  Guides endpoints: " + str(guide_routes))
    print("  Evaluations endpoints: " + str(eval_routes))
    
    return True

if __name__ == '__main__':
    print("=" * 60)
    print("EduGen Integration Test")
    print("=" * 60)
    
    success = True
    success = test_imports() and success
    success = test_bloom_taxonomy() and success
    success = test_routers() and success
    
    print("\n" + "=" * 60)
    if success:
        print("[PASS] All integration tests passed!")
        print("=" * 60)
        sys.exit(0)
    else:
        print("[FAIL] Some tests failed. Review errors above.")
        print("=" * 60)
        sys.exit(1)
