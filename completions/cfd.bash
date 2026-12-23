# bash completion for cfd

_cfd_complete() {
    local cur prev opts
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"

    opts="-H --hidden -I --no-ignore --no-ignore-vcs --no-ignore-parent --no-require-git \
          --ignore-file --ignore-contain -u --unrestricted -s --case-sensitive -i --ignore-case \
          -g --glob -F --fixed-strings --exact --regex --and -p --full-path -a --absolute-path \
          -l --list-details -L --follow -d --max-depth --min-depth --exact-depth --prune \
          --one-file-system --tracked -t --type -e --extension -E --exclude -S --size \
          --changed-within --changed-before -o --owner -C --base-directory --search-path \
          -x --exec -X --exec-batch --batch-size -j --threads -1 --max-results -0 --print0 \
          -c --color --hyperlink --strip-cwd-prefix --path-separator --format -q --quiet \
          --show-errors -h --help -V --version"

    case "${prev}" in
        -t|--type)
            COMPREPLY=( $(compgen -W "f file d directory l symlink x executable e empty s socket p pipe b block-device c char-device" -- "${cur}") )
            return 0
            ;;
        -c|--color|--hyperlink|--strip-cwd-prefix)
            COMPREPLY=( $(compgen -W "auto always never" -- "${cur}") )
            return 0
            ;;
        -C|--base-directory|--search-path)
            COMPREPLY=( $(compgen -d -- "${cur}") )
            return 0
            ;;
        --ignore-file)
            COMPREPLY=( $(compgen -f -- "${cur}") )
            return 0
            ;;
        -d|--max-depth|--min-depth|--exact-depth|-j|--threads|--max-results|--batch-size|\
        -e|--extension|-E|--exclude|-S|--size|--changed-within|--changed-before|\
        -o|--owner|--and|--ignore-contain|--path-separator|--format)
            return 0
            ;;
    esac

    if [[ "${cur}" == -* ]]; then
        COMPREPLY=( $(compgen -W "${opts}" -- "${cur}") )
        return 0
    fi

    COMPREPLY=( $(compgen -f -- "${cur}") )
}

complete -F _cfd_complete cfd
