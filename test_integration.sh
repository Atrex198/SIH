#!/bin/bash

echo "🧪 Testing Metro-Railway Integration Fix"
echo "========================================"

# Function to test a mode
test_mode() {
    local mode=$1
    echo
    echo "🔄 Testing $mode mode..."
    
    # Switch to mode
    echo "  📝 Switching to $mode mode..."
    curl -s "http://localhost:5003/api/switch-mode/$mode" > /dev/null
    
    # Start simulation
    echo "  🚀 Starting simulation..."
    result=$(curl -s "http://localhost:5003/api/start-simulation")
    
    # Extract counts
    railway_count=$(echo "$result" | python3 -c "import sys,json; data=json.load(sys.stdin); print(data.get('railway_trains', 0))")
    metro_count=$(echo "$result" | python3 -c "import sys,json; data=json.load(sys.stdin); print(data.get('metro_trains', 0))")
    message=$(echo "$result" | python3 -c "import sys,json; data=json.load(sys.stdin); print(data.get('message', 'No message'))")
    
    echo "  📊 Results:"
    echo "    - Message: $message"
    echo "    - Railway trains: $railway_count"
    echo "    - Metro trains: $metro_count"
    
    # Validate results
    case $mode in
        "RAILWAY")
            if [[ $railway_count -eq 100 && $metro_count -eq 0 ]]; then
                echo "  ✅ RAILWAY mode: PASSED"
            else
                echo "  ❌ RAILWAY mode: FAILED (expected 100 railway, 0 metro)"
            fi
            ;;
        "METRO")
            if [[ $railway_count -eq 0 && $metro_count -eq 100 ]]; then
                echo "  ✅ METRO mode: PASSED"
            else
                echo "  ❌ METRO mode: FAILED (expected 0 railway, 100 metro)"
            fi
            ;;
        "COMBINED")
            if [[ $railway_count -eq 100 && $metro_count -eq 100 ]]; then
                echo "  ✅ COMBINED mode: PASSED"
            else
                echo "  ❌ COMBINED mode: FAILED (expected 100 railway, 100 metro)"
            fi
            ;;
    esac
    
    # Stop simulation
    curl -s "http://localhost:5003/api/stop-simulation" > /dev/null
}

# Check if server is running
if ! curl -s "http://localhost:5003/api/trains" > /dev/null; then
    echo "❌ Server not responding at http://localhost:5003"
    echo "Please start the server first with:"
    echo "cd '/home/atharva/Work/Sih (Copy 4)/ai-train-traffic-control' && source venv/bin/activate && python3 live_railway_ai_simulation.py"
    exit 1
fi

echo "✅ Server is running"

# Test each mode
test_mode "RAILWAY"
test_mode "METRO" 
test_mode "COMBINED"

echo
echo "🏁 Testing complete!"