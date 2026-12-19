nr_runs=2
version="v5"

# the OpenAI key comes from the environment; never write it into this file
: "${OPENAI_API_KEY:?set OPENAI_API_KEY in your environment first}"

# python batch_runner.py -c "CAP" -ks -s GPTDirect -m gpt-6.2-astra-low -v -r $nr_runs -f $version
python batch_runner.py -c "CAP" -mg -ks -s GPTDirect -m gpt-6.2-astra-low -v -r $nr_runs -f $version

# python batch_runner.py -c "CAP" -ks -s GPTDirect -m gpt-6.2-astra-low -v -r $nr_runs -f $version -op
# python batch_runner.py -c "CAP" -mg -ks -s GPTDirect -m gpt-6.2-astra-low -v -r $nr_runs -f $version -op