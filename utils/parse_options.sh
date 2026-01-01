#!/usr/bin/env bash
# Parse --option value pairs into shell variables, Kaldi-style.
#
# A variable must already be assigned a default before it can be set from the
# command line; that is what makes `run.sh --stage 2` self-documenting -- the
# accepted options are exactly the variables declared at the top of the script.

while true; do
  # ${1:-} rather than $1: the caller runs under `set -u`, and the last
  # iteration reaches here with no arguments left.
  case "${1:-}" in
  --help|-h) if [ -z "${help_message:-}" ]; then echo "No help found." 1>&2;
    else printf "%s\n" "$help_message" 1>&2; fi; exit 0 ;;
  --*=*) echo "$0: options use '--opt value', not '--opt=value'" 1>&2; exit 1 ;;
  --*)
    name=$(echo "$1" | sed s/^--// | sed s/-/_/g)
    eval '[ -z "${'"$name"'+xxx}" ]' && echo "$0: invalid option $1" 1>&2 && exit 1
    oldval="$(eval echo \$$name)"
    # Booleans are restricted to true/false so that typos fail loudly.
    if [ "$oldval" == "true" ] || [ "$oldval" == "false" ]; then was_bool=true;
    else was_bool=false; fi
    eval $name=\"\$2\"
    if $was_bool && [[ "$2" != "true" && "$2" != "false" ]]; then
      echo "$0: expected 'true' or 'false' for --$1, got '$2'" 1>&2; exit 1
    fi
    shift 2 ;;
  *) break ;;
  esac
done

true
